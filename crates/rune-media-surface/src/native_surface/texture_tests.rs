use super::gpu_tests::{Gpu, draw, pixel};
use super::transfer_tests::{pixel_f16, render_into};
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

macro_rules! on_each_backend {
    ($wgpu:ident, $metal:ident, $body:ident) => {
        #[test]
        fn $wgpu() {
            let Some(gpu) = Gpu::headless_wgpu() else { return };
            $body(gpu);
        }
        #[cfg(all(target_vendor = "apple", feature = "metal-backend"))]
        #[test]
        fn $metal() {
            let Some(gpu) = Gpu::try_new(rune_gpu::metal::instance()) else { return };
            $body(gpu);
        }
    };
}

fn srgb_u8(x: f32) -> u8 {
    let x = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (x.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x007f_ffff;
    if exp > 15 {
        return sign | 0x7c00;
    }
    if exp < -14 {
        let shift = -14 - exp;
        if shift > 10 {
            return sign;
        }
        let sub = (0x0080_0000 | mant) >> (shift + 13);
        return sign | (sub as u16);
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_mant = ((mant + 0x1000) >> 13) as u16;
    sign | (h_exp + h_mant)
}

fn create_2d_texture(
    device: &rune_gpu::Device,
    width: u32,
    height: u32,
    format: rune_gpu::TextureFormat,
    usage: rune_gpu::TextureUsages,
) -> rune_gpu::Texture {
    device.create_texture(&rune_gpu::TextureDescriptor {
        label: Some("gpu-texture-test"),
        size: rune_gpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: rune_gpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn clear_texture(
    gpu: &Gpu,
    texture: &rune_gpu::Texture,
    color: rune_gpu::Color,
) {
    let view = texture.create_view(&Default::default());
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let _pass = encoder.begin_render_pass(&rune_gpu::RenderPassDescriptor {
            label: Some("gpu-texture-test-clear"),
            color_attachments: &[Some(rune_gpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: rune_gpu::Operations {
                    load: rune_gpu::LoadOp::Clear(color),
                    store: rune_gpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
    }
    gpu.queue.submit([encoder.finish()]);
}

fn write_quadrant_texture(
    gpu: &Gpu,
    format: rune_gpu::TextureFormat,
    quads_rgba_srgb: [[u8; 4]; 4],
) -> rune_gpu::Texture {
    let (w, h) = (16u32, 16u32);
    let tex = create_2d_texture(
        &gpu.device,
        w,
        h,
        format,
        rune_gpu::TextureUsages::TEXTURE_BINDING | rune_gpu::TextureUsages::COPY_DST,
    );
    let bpp: u32 = if format == rune_gpu::TextureFormat::Rgba16Float { 8 } else { 4 };
    let mut bytes = Vec::with_capacity((w * h * bpp) as usize);
    for y in 0..h {
        for x in 0..w {
            let qi = usize::from(y >= h / 2) * 2 + usize::from(x >= w / 2);
            let [r, g, b, a] = quads_rgba_srgb[qi];
            match format {
                rune_gpu::TextureFormat::Rgba8Unorm | rune_gpu::TextureFormat::Rgba8UnormSrgb => {
                    bytes.extend_from_slice(&[r, g, b, a]);
                }
                rune_gpu::TextureFormat::Bgra8Unorm | rune_gpu::TextureFormat::Bgra8UnormSrgb => {
                    bytes.extend_from_slice(&[b, g, r, a]);
                }
                rune_gpu::TextureFormat::Rgba16Float => {
                    let lin_r = linear(r as f32 / 255.0, Transfer::Srgb);
                    let lin_g = linear(g as f32 / 255.0, Transfer::Srgb);
                    let lin_b = linear(b as f32 / 255.0, Transfer::Srgb);
                    let af = a as f32 / 255.0;
                    for ch in [lin_r, lin_g, lin_b, af] {
                        bytes.extend_from_slice(&f32_to_f16(ch).to_le_bytes());
                    }
                }
                other => panic!("unexpected test format {other:?}"),
            }
        }
    }
    gpu.queue.write_texture(
        rune_gpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: rune_gpu::Origin3d::ZERO,
            aspect: rune_gpu::TextureAspect::All,
        },
        &bytes,
        rune_gpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * bpp),
            rows_per_image: Some(h),
        },
        rune_gpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    tex
}

on_each_backend!(
    gpu_texture_validation_rejects_invalid_descriptors,
    gpu_texture_validation_rejects_invalid_descriptors_on_metal,
    gpu_texture_validation_rejects_invalid_descriptors_on
);
fn gpu_texture_validation_rejects_invalid_descriptors_on(gpu: Gpu) {
    let surface = NativeSurface::new();

    // 1. Unsupported texture formats.
    for fmt in [
        rune_gpu::TextureFormat::R8Unorm,
        rune_gpu::TextureFormat::Rg8Unorm,
        rune_gpu::TextureFormat::Rgba8Sint,
        rune_gpu::TextureFormat::Rgba32Float,
        rune_gpu::TextureFormat::Depth24Plus,
        rune_gpu::TextureFormat::Rgb10a2Unorm,
    ] {
        let tex = create_2d_texture(
            &gpu.device,
            8,
            8,
            fmt,
            rune_gpu::TextureUsages::TEXTURE_BINDING,
        );
        let err = surface
            .push_gpu_texture(tex, ColorInfo::default(), 1)
            .expect_err("unsupported format must fail validation");
        assert!(
            err.contains("unsupported GPU texture format"),
            "unexpected error for {fmt:?}: {err}"
        );
    }

    // 2. Missing TEXTURE_BINDING usage.
    let no_binding = create_2d_texture(
        &gpu.device,
        8,
        8,
        rune_gpu::TextureFormat::Rgba8Unorm,
        rune_gpu::TextureUsages::RENDER_ATTACHMENT | rune_gpu::TextureUsages::COPY_DST,
    );
    let err = surface
        .push_gpu_texture(no_binding, ColorInfo::default(), 2)
        .expect_err("missing TEXTURE_BINDING must fail");
    assert!(err.contains("TEXTURE_BINDING"), "unexpected error: {err}");

    // 3. Multisampled texture (sample_count == 4).
    let msaa = gpu.device.create_texture(&rune_gpu::TextureDescriptor {
        label: Some("msaa-test"),
        size: rune_gpu::Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 4,
        dimension: rune_gpu::TextureDimension::D2,
        format: rune_gpu::TextureFormat::Rgba8Unorm,
        usage: rune_gpu::TextureUsages::RENDER_ATTACHMENT | rune_gpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let err = surface
        .push_gpu_texture(msaa, ColorInfo::default(), 3)
        .expect_err("MSAA texture must fail");
    assert!(err.contains("sample_count"), "unexpected error: {err}");

    // 4. Non-2D textures (D1 and D3).
    for (dim, depth) in [
        (rune_gpu::TextureDimension::D1, 1),
        (rune_gpu::TextureDimension::D3, 2),
    ] {
        let tex = gpu.device.create_texture(&rune_gpu::TextureDescriptor {
            label: Some("non-2d-test"),
            size: rune_gpu::Extent3d {
                width: 8,
                height: if dim == rune_gpu::TextureDimension::D1 { 1 } else { 8 },
                depth_or_array_layers: depth,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: dim,
            format: rune_gpu::TextureFormat::Rgba8Unorm,
            usage: rune_gpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let err = surface
            .push_gpu_texture(tex, ColorInfo::default(), 4)
            .expect_err("non-2D texture must fail");
        assert!(err.contains("TextureDimension::D2"), "unexpected error: {err}");
    }

    // 5. 2D texture array (depth_or_array_layers > 1).
    let array_tex = gpu.device.create_texture(&rune_gpu::TextureDescriptor {
        label: Some("d2-array-test"),
        size: rune_gpu::Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 2,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: rune_gpu::TextureDimension::D2,
        format: rune_gpu::TextureFormat::Rgba8Unorm,
        usage: rune_gpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let err = surface
        .push_gpu_texture(array_tex, ColorInfo::default(), 5)
        .expect_err("2D array texture must fail");
    assert!(
        err.contains("depth_or_array_layers"),
        "unexpected error: {err}"
    );

    // 6. Incompatible non-sRGB transfer curves on hardware-sRGB texture formats.
    for fmt in [
        rune_gpu::TextureFormat::Rgba8UnormSrgb,
        rune_gpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        for transfer in [Transfer::Bt709, Transfer::Pq, Transfer::Hlg] {
            let tex = create_2d_texture(
                &gpu.device,
                8,
                8,
                fmt,
                rune_gpu::TextureUsages::TEXTURE_BINDING,
            );
            let err = surface
                .push_gpu_texture(
                    tex,
                    ColorInfo {
                        transfer,
                        ..ColorInfo::default()
                    },
                    6,
                )
                .expect_err("non-sRGB transfer on *-srgb texture must fail");
            assert!(err.contains("hardware sRGB"), "unexpected error: {err}");
        }
    }

    // 7. Invalid orientation and on_release firing immediately on validation failure.
    let valid_tex = create_2d_texture(
        &gpu.device,
        8,
        8,
        rune_gpu::TextureFormat::Rgba8Unorm,
        rune_gpu::TextureUsages::TEXTURE_BINDING,
    );
    surface
        .push_gpu_texture(valid_tex.clone(), ColorInfo::default(), 10)
        .unwrap();
    let released = Arc::new(AtomicUsize::new(0));
    let released_cb = released.clone();
    let err = surface
        .push_gpu_texture_oriented_on_release(
            valid_tex,
            ColorInfo::default(),
            11,
            Orient([0, 0, 0, 0]),
            move || {
                released_cb.fetch_add(1, Ordering::SeqCst);
            },
        )
        .expect_err("invalid Orient must fail");
    assert!(err.contains("orientation"), "unexpected error: {err}");
    assert_eq!(
        released.load(Ordering::SeqCst),
        1,
        "on_release must fire once on validation error"
    );
    assert_eq!(
        surface.latest().unwrap().id,
        10,
        "failed push must preserve previous valid frame"
    );
}

on_each_backend!(
    gpu_texture_all_formats_render_exact_pixels_linear_and_srgb,
    gpu_texture_all_formats_render_exact_pixels_linear_and_srgb_on_metal,
    gpu_texture_all_formats_render_exact_pixels_linear_and_srgb_on
);
fn gpu_texture_all_formats_render_exact_pixels_linear_and_srgb_on(gpu: Gpu) {
    let mut lin_renderer = SurfaceRenderer::new(&gpu.device, rune_gpu::TextureFormat::Rgba8UnormSrgb);
    let mut srgb_renderer = SurfaceRenderer::new(&gpu.device, rune_gpu::TextureFormat::Rgba8Unorm);
    let mut f16_renderer = SurfaceRenderer::new(&gpu.device, rune_gpu::TextureFormat::Rgba16Float);
    assert!(!lin_renderer.srgb_blend());
    assert!(srgb_renderer.srgb_blend());
    assert!(!f16_renderer.srgb_blend());

    // Asymmetric channels (200, 128, 60) catch both R<->B swizzle bugs and double-gamma bugs
    // (double-gamma drops 128 -> ~55!). Bottom-right tests straight-alpha premultiplication.
    let quads: [[u8; 4]; 4] = [
        [200, 128, 60, 255],
        [255, 0, 0, 255],
        [0, 0, 255, 255],
        [200, 128, 60, 128],
    ];
    let sample_pts = [(4u32, 4u32), (12, 4), (4, 12), (12, 12)];

    let cases: &[(rune_gpu::TextureFormat, ColorInfo, Format)] = &[
        (rune_gpu::TextureFormat::Rgba8Unorm, ColorInfo::default(), Format::Bgra),
        (rune_gpu::TextureFormat::Bgra8Unorm, ColorInfo::default(), Format::Bgra),
        (rune_gpu::TextureFormat::Rgba8UnormSrgb, ColorInfo::default(), Format::Bgra),
        (
            rune_gpu::TextureFormat::Rgba8UnormSrgb,
            ColorInfo {
                transfer: Transfer::Linear,
                ..ColorInfo::default()
            },
            Format::Bgra,
        ),
        (rune_gpu::TextureFormat::Bgra8UnormSrgb, ColorInfo::default(), Format::Bgra),
        (
            rune_gpu::TextureFormat::Bgra8UnormSrgb,
            ColorInfo {
                transfer: Transfer::Linear,
                ..ColorInfo::default()
            },
            Format::Bgra,
        ),
        (
            rune_gpu::TextureFormat::Rgba16Float,
            ColorInfo {
                transfer: Transfer::Linear,
                ..ColorInfo::default()
            },
            Format::Rgba16Float,
        ),
    ];

    let surface = NativeSurface::new();
    let mut frame_id = 0u64;
    for &(tex_fmt, color, expected_surface_fmt) in cases {
        frame_id += 1;
        let tex = write_quadrant_texture(&gpu, tex_fmt, quads);
        surface.push_gpu_texture(tex, color, frame_id).unwrap();
        let latest = surface.latest().unwrap();
        assert_eq!(latest.size, [16, 16]);
        assert_eq!(latest.format, expected_surface_fmt);

        let draws = [draw(&surface, [0.0, 0.0, 16.0, 16.0])];
        let lin_px = render_into(
            &gpu,
            &mut lin_renderer,
            &draws,
            (16, 16),
            rune_gpu::TextureFormat::Rgba8UnormSrgb,
        );
        let srgb_px = render_into(
            &gpu,
            &mut srgb_renderer,
            &draws,
            (16, 16),
            rune_gpu::TextureFormat::Rgba8Unorm,
        );
        let f16_px = render_into(
            &gpu,
            &mut f16_renderer,
            &draws,
            (16, 16),
            rune_gpu::TextureFormat::Rgba16Float,
        );

        for (qi, &(x, y)) in sample_pts.iter().enumerate() {
            let [r, g, b, a_u8] = quads[qi];
            let a = a_u8 as f32 / 255.0;
            let lin_rgb = [
                linear(r as f32 / 255.0, Transfer::Srgb),
                linear(g as f32 / 255.0, Transfer::Srgb),
                linear(b as f32 / 255.0, Transfer::Srgb),
            ];
            let want_lin = [
                srgb_u8(lin_rgb[0] * a),
                srgb_u8(lin_rgb[1] * a),
                srgb_u8(lin_rgb[2] * a),
                a_u8,
            ];
            let want_srgb = [
                ((r as f32) * a).round() as u8,
                ((g as f32) * a).round() as u8,
                ((b as f32) * a).round() as u8,
                a_u8,
            ];

            let got_lin = pixel(&lin_px, 16, x, y);
            let got_srgb = pixel(&srgb_px, 16, x, y);
            let got_f16 = pixel_f16(&f16_px, 16, x, y);

            for c in 0..4 {
                assert!(
                    got_lin[c].abs_diff(want_lin[c]) <= 1,
                    "{tex_fmt:?} ({color:?}) quad {qi} linear target ch {c}: got {got_lin:?}, want {want_lin:?}"
                );
                assert!(
                    got_srgb[c].abs_diff(want_srgb[c]) <= 1,
                    "{tex_fmt:?} ({color:?}) quad {qi} srgb target ch {c}: got {got_srgb:?}, want {want_srgb:?}"
                );
            }
            for c in 0..3 {
                assert!(
                    (got_f16[c] - lin_rgb[c] * a).abs() < 0.015,
                    "{tex_fmt:?} ({color:?}) quad {qi} f16 ch {c}: got {got_f16:?}, want {:?}",
                    lin_rgb.map(|v| v * a)
                );
            }
            assert!((got_f16[3] - a).abs() < 0.01);
        }
    }

    // Pure GPU render-pass write (LoadOp::Clear) into each format with zero CPU texture uploads.
    let linear_clear = rune_gpu::Color {
        r: 0.25,
        g: 0.50,
        b: 0.75,
        a: 1.0,
    };
    let srgb_clear = rune_gpu::Color {
        r: 200.0 / 255.0,
        g: 128.0 / 255.0,
        b: 60.0 / 255.0,
        a: 1.0,
    };
    for (fmt, clear_col, push_color, want_srgb) in [
        (
            rune_gpu::TextureFormat::Rgba8Unorm,
            srgb_clear,
            ColorInfo::default(),
            [200u8, 128, 60, 255],
        ),
        (
            rune_gpu::TextureFormat::Bgra8Unorm,
            srgb_clear,
            ColorInfo::default(),
            [200u8, 128, 60, 255],
        ),
        (
            rune_gpu::TextureFormat::Rgba8UnormSrgb,
            linear_clear,
            ColorInfo::default(),
            [srgb_u8(0.25), srgb_u8(0.50), srgb_u8(0.75), 255],
        ),
        (
            rune_gpu::TextureFormat::Bgra8UnormSrgb,
            linear_clear,
            ColorInfo::default(),
            [srgb_u8(0.25), srgb_u8(0.50), srgb_u8(0.75), 255],
        ),
        (
            rune_gpu::TextureFormat::Rgba16Float,
            linear_clear,
            ColorInfo {
                transfer: Transfer::Linear,
                ..ColorInfo::default()
            },
            [srgb_u8(0.25), srgb_u8(0.50), srgb_u8(0.75), 255],
        ),
    ] {
        frame_id += 1;
        let rt_tex = create_2d_texture(
            &gpu.device,
            16,
            16,
            fmt,
            rune_gpu::TextureUsages::RENDER_ATTACHMENT | rune_gpu::TextureUsages::TEXTURE_BINDING,
        );
        clear_texture(&gpu, &rt_tex, clear_col);
        surface.push_gpu_texture(rt_tex, push_color, frame_id).unwrap();
        let px = render_into(
            &gpu,
            &mut lin_renderer,
            &[draw(&surface, [0.0, 0.0, 16.0, 16.0])],
            (16, 16),
            rune_gpu::TextureFormat::Rgba8UnormSrgb,
        );
        let got = pixel(&px, 16, 8, 8);
        for c in 0..4 {
            assert!(
                got[c].abs_diff(want_srgb[c]) <= 1,
                "GPU render-target {fmt:?} ch {c}: got {got:?}, want {want_srgb:?}"
            );
        }
    }

    // Wide-gamut Display P3 on Rgba8UnormSrgb: hardware sRGB decode + shader P3->sRGB matrix.
    frame_id += 1;
    let p3_tex = create_2d_texture(
        &gpu.device,
        8,
        8,
        rune_gpu::TextureFormat::Rgba8UnormSrgb,
        rune_gpu::TextureUsages::RENDER_ATTACHMENT | rune_gpu::TextureUsages::TEXTURE_BINDING,
    );
    clear_texture(
        &gpu,
        &p3_tex,
        rune_gpu::Color {
            r: 1.0,
            g: 0.0,
            b: 0.0,
            a: 1.0,
        },
    );
    surface
        .push_gpu_texture(
            p3_tex,
            ColorInfo {
                gamut: ColorGamut::DisplayP3,
                ..ColorInfo::default()
            },
            frame_id,
        )
        .unwrap();
    let p3_f16 = render_into(
        &gpu,
        &mut f16_renderer,
        &[draw(&surface, [0.0, 0.0, 8.0, 8.0])],
        (8, 8),
        rune_gpu::TextureFormat::Rgba16Float,
    );
    let got_p3 = pixel_f16(&p3_f16, 8, 4, 4);
    assert!(
        got_p3[0] > 1.2 && got_p3[1] < -0.04 && got_p3[2] < -0.015,
        "Display P3 Rgba8UnormSrgb must preserve wide-gamut primaries on f16: {got_p3:?}"
    );
}

on_each_backend!(
    gpu_texture_reusable_handle_updates_damage_and_caches_bind_group,
    gpu_texture_reusable_handle_updates_damage_and_caches_bind_group_on_metal,
    gpu_texture_reusable_handle_updates_damage_and_caches_bind_group_on
);
fn gpu_texture_reusable_handle_updates_damage_and_caches_bind_group_on(gpu: Gpu) {
    let mut renderer = SurfaceRenderer::new(&gpu.device, rune_gpu::TextureFormat::Rgba8UnormSrgb);
    let surface = NativeSurface::new();
    let draws = [draw(&surface, [0.0, 0.0, 16.0, 16.0])];

    let reusable = create_2d_texture(
        &gpu.device,
        16,
        16,
        rune_gpu::TextureFormat::Rgba8UnormSrgb,
        rune_gpu::TextureUsages::RENDER_ATTACHMENT | rune_gpu::TextureUsages::TEXTURE_BINDING,
    );

    // Frame 1: clear reusable texture to red-ish linear color.
    let rel1 = Arc::new(AtomicUsize::new(0));
    let rel1_cb = rel1.clone();
    clear_texture(
        &gpu,
        &reusable,
        rune_gpu::Color {
            r: 0.8,
            g: 0.1,
            b: 0.05,
            a: 1.0,
        },
    );
    surface
        .push_gpu_texture_on_release(reusable.clone(), ColorInfo::default(), 1, move || {
            rel1_cb.fetch_add(1, Ordering::SeqCst);
        })
        .unwrap();

    // Direct SurfaceImporter::import must return the exact same texture handle with zero copies.
    let mut importer = SurfaceImporter::new(&gpu.device);
    let direct = importer.import(&gpu.queue, &surface).unwrap().unwrap();
    assert_eq!(direct.texture(), &reusable, "import must be zero-copy");
    assert_eq!(direct.planes().len(), 1);
    drop(direct);
    importer.clear();

    let px1 = render_into(
        &gpu,
        &mut renderer,
        &draws,
        (16, 16),
        rune_gpu::TextureFormat::Rgba8UnormSrgb,
    );
    assert_eq!(renderer.active_damage_rects(), &[[0, 0, 16, 16]]);
    assert_eq!(renderer.kept_bind_counts(), vec![0]);
    let want1 = [srgb_u8(0.8), srgb_u8(0.1), srgb_u8(0.05), 255];
    let got1 = pixel(&px1, 16, 8, 8);
    for c in 0..4 {
        assert!(got1[c].abs_diff(want1[c]) <= 1, "frame 1 ch {c}: {got1:?} vs {want1:?}");
    }

    // Preparing again without a new push must report zero damage.
    renderer.prepare(&gpu.device, &gpu.queue, &draws, (16, 16));
    assert!(
        renderer.active_damage_rects().is_empty(),
        "stationary surface must produce zero damage"
    );

    // Frame 2: overwrite the EXACT SAME texture handle with green-ish linear color and bump frame_id.
    let rel2 = Arc::new(AtomicUsize::new(0));
    let rel2_cb = rel2.clone();
    clear_texture(
        &gpu,
        &reusable,
        rune_gpu::Color {
            r: 0.05,
            g: 0.75,
            b: 0.25,
            a: 1.0,
        },
    );
    surface
        .push_gpu_texture_on_release(reusable.clone(), ColorInfo::default(), 2, move || {
            rel2_cb.fetch_add(1, Ordering::SeqCst);
        })
        .unwrap();
    let px2 = render_into(
        &gpu,
        &mut renderer,
        &draws,
        (16, 16),
        rune_gpu::TextureFormat::Rgba8UnormSrgb,
    );
    assert_eq!(
        renderer.active_damage_rects(),
        &[[0, 0, 16, 16]],
        "re-pushing the same texture handle with a new frame_id must mark the surface dirty"
    );
    assert!(
        !renderer.changed_before_instances().is_empty(),
        "re-pushing must report changed_before_instances"
    );
    assert_eq!(
        renderer.kept_bind_counts(),
        vec![0],
        "same texture handle reuses Prepared::bind in place without growing binds"
    );
    let want2 = [srgb_u8(0.05), srgb_u8(0.75), srgb_u8(0.25), 255];
    let got2 = pixel(&px2, 16, 8, 8);
    for c in 0..4 {
        assert!(got2[c].abs_diff(want2[c]) <= 1, "frame 2 ch {c}: {got2:?} vs {want2:?}");
    }
    assert_eq!(
        rel1.load(Ordering::SeqCst),
        1,
        "frame 1 on_release must fire once superseded and GPU completed"
    );

    // Frame 3: double-buffered ping-pong between two reusable textures caches bind groups cleanly.
    let second = create_2d_texture(
        &gpu.device,
        16,
        16,
        rune_gpu::TextureFormat::Rgba8UnormSrgb,
        rune_gpu::TextureUsages::RENDER_ATTACHMENT | rune_gpu::TextureUsages::TEXTURE_BINDING,
    );
    clear_texture(
        &gpu,
        &second,
        rune_gpu::Color {
            r: 0.1,
            g: 0.2,
            b: 0.9,
            a: 1.0,
        },
    );
    surface
        .push_gpu_texture(second.clone(), ColorInfo::default(), 3)
        .unwrap();
    let px3 = render_into(
        &gpu,
        &mut renderer,
        &draws,
        (16, 16),
        rune_gpu::TextureFormat::Rgba8UnormSrgb,
    );
    assert_eq!(
        renderer.kept_bind_counts(),
        vec![1],
        "switching between reusable GPU textures keeps prior bind group cached"
    );
    let want3 = [srgb_u8(0.1), srgb_u8(0.2), srgb_u8(0.9), 255];
    let got3 = pixel(&px3, 16, 8, 8);
    for c in 0..4 {
        assert!(got3[c].abs_diff(want3[c]) <= 1, "frame 3 ch {c}: {got3:?} vs {want3:?}");
    }
    assert_eq!(
        rel2.load(Ordering::SeqCst),
        1,
        "frame 2 on_release must fire once superseded and GPU completed"
    );

    // Caller's original `reusable` texture is still valid and renders on Frame 4.
    clear_texture(
        &gpu,
        &reusable,
        rune_gpu::Color {
            r: 0.9,
            g: 0.9,
            b: 0.1,
            a: 1.0,
        },
    );
    surface
        .push_gpu_texture(reusable.clone(), ColorInfo::default(), 4)
        .unwrap();
    let px4 = render_into(
        &gpu,
        &mut renderer,
        &draws,
        (16, 16),
        rune_gpu::TextureFormat::Rgba8UnormSrgb,
    );
    assert_eq!(renderer.kept_bind_counts(), vec![1]);
    let want4 = [srgb_u8(0.9), srgb_u8(0.9), srgb_u8(0.1), 255];
    let got4 = pixel(&px4, 16, 8, 8);
    for c in 0..4 {
        assert!(got4[c].abs_diff(want4[c]) <= 1, "frame 4 ch {c}: {got4:?} vs {want4:?}");
    }

    // Oriented GPU texture (90 deg CW): left column red -> top row red.
    let oriented_tex = write_quadrant_texture(
        &gpu,
        rune_gpu::TextureFormat::Rgba8Unorm,
        [
            [255, 0, 0, 255],
            [0, 0, 255, 255],
            [255, 0, 0, 255],
            [0, 0, 255, 255],
        ],
    );
    surface
        .push_gpu_texture_oriented(oriented_tex, ColorInfo::default(), 5, Orient::ROTATE_90_CW)
        .unwrap();
    let px5 = render_into(
        &gpu,
        &mut renderer,
        &draws,
        (16, 16),
        rune_gpu::TextureFormat::Rgba8UnormSrgb,
    );
    assert_eq!(pixel(&px5, 16, 8, 4), [255, 0, 0, 255], "rotated top must be red");
    assert_eq!(pixel(&px5, 16, 8, 12), [0, 0, 255, 255], "rotated bottom must be blue");
}
