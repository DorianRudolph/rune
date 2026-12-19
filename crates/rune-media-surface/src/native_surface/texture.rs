//! Zero-copy same-device `rune_gpu::Texture` input for [`NativeSurface`].
//!
//! Applications sharing a GPU device with Rune (for example via
//! `App::with_gpu(Gpu::try_from_wgpu(...))` or inside a custom compositor) can render directly
//! into a `rune_gpu::Texture` on the shared `Device`/`Queue` and publish it via
//! [`NativeSurface::push_gpu_texture`] without CPU readbacks or OS-specific handle FFI.

#![forbid(unsafe_code)]

use super::*;

pub(super) fn validate_gpu_texture(
    texture: &rune_gpu::Texture,
    color: ColorInfo,
    orient: Orient,
) -> Result<([u32; 2], Format, ColorInfo), String> {
    validate_orient(orient)?;
    if texture.dimension() != rune_gpu::TextureDimension::D2 {
        return Err(format!(
            "GPU texture native surface requires TextureDimension::D2, got {:?}",
            texture.dimension()
        ));
    }
    if texture.depth_or_array_layers() != 1 {
        return Err(format!(
            "GPU texture native surface requires a single 2D layer (depth_or_array_layers == 1), got {}",
            texture.depth_or_array_layers()
        ));
    }
    let size = [texture.width(), texture.height()];
    gpu_frame::validate_gpu_size(size)?;
    if !texture.usage().contains(rune_gpu::TextureUsages::TEXTURE_BINDING) {
        return Err(
            "GPU texture native surface requires TextureUsages::TEXTURE_BINDING".into(),
        );
    }
    if texture.sample_count() != 1 {
        return Err(format!(
            "GPU texture native surface requires sample_count == 1 (non-MSAA), got {}",
            texture.sample_count()
        ));
    }
    let (format, effective_color) = match texture.format() {
        rune_gpu::TextureFormat::Rgba8Unorm | rune_gpu::TextureFormat::Bgra8Unorm => {
            (Format::Bgra, color)
        }
        rune_gpu::TextureFormat::Rgba8UnormSrgb | rune_gpu::TextureFormat::Bgra8UnormSrgb => {
            match color.transfer {
                Transfer::Srgb | Transfer::Linear => (
                    Format::Bgra,
                    ColorInfo {
                        transfer: Transfer::Linear,
                        ..color
                    },
                ),
                other => {
                    return Err(format!(
                        "sRGB GPU texture format {:?} performs hardware sRGB decoding on sample \
                         and is incompatible with Transfer::{other:?}; use Transfer::Srgb or \
                         Transfer::Linear (or a non-sRGB texture format)",
                        texture.format()
                    ));
                }
            }
        }
        rune_gpu::TextureFormat::Rgba16Float => (Format::Rgba16Float, color),
        unsupported => {
            return Err(format!(
                "unsupported GPU texture format {:?}; expected Rgba8Unorm, Bgra8Unorm, \
                 Rgba8UnormSrgb, Bgra8UnormSrgb, or Rgba16Float",
                unsupported
            ));
        }
    };
    Ok((size, format, effective_color))
}

impl NativeSurface {
    fn push_gpu_texture_inner(
        &self,
        texture: rune_gpu::Texture,
        color: ColorInfo,
        frame_id: u64,
        orient: Orient,
        release: Option<Arc<release::ReleaseGuard>>,
    ) -> Result<(), String> {
        let (size, format, effective_color) = match validate_gpu_texture(&texture, color, orient) {
            Ok(validated) => validated,
            Err(err) => {
                drop(texture);
                drop(release);
                return Err(err);
            }
        };
        let mut frame = Frame::from_source(
            frame_id,
            Source::GpuTexture(types::GpuTextureSource(texture)),
            size,
            format,
            effective_color,
            None,
            orient,
            crate::frame::FrameStorageKind::Gpu,
        );
        frame.release = release;
        self.replace(frame);
        Ok(())
    }

    /// Shows a `rune_gpu::Texture` created on Rune's shared GPU device without copying or CPU
    /// readbacks.
    ///
    /// Intended for applications sharing a `Device`/`Queue` with Rune (for example via
    /// `App::with_gpu(Gpu::try_from_wgpu(...))`) that render a custom GPU canvas into an offscreen
    /// texture and composite it beneath Rune UI elements.
    ///
    /// # Validation
    /// Rejects textures that are not single-layer 2D (`TextureDimension::D2`,
    /// `depth_or_array_layers == 1`), have zero or oversized (`> 16384`) dimensions, lack
    /// `TextureUsages::TEXTURE_BINDING`, are multisampled (`sample_count != 1`), or use an
    /// unsupported format. Supported `TextureFormat`s are `Rgba8Unorm`, `Bgra8Unorm`,
    /// `Rgba8UnormSrgb`, `Bgra8UnormSrgb`, and `Rgba16Float`.
    ///
    /// # Reuse & dirty tracking
    /// Callers may render into the **same** `rune_gpu::Texture` on successive frames and push a
    /// clone with an incrementing `frame_id`: each push advances the surface revision so Rune
    /// marks the damaged region dirty and recomposites, while [`SurfaceRenderer`] reuses its
    /// cached bind group with zero allocations. All producer writes to `texture` must be submitted
    /// to the shared `Queue` before Rune draws the frame. Rune retains a cloned texture handle
    /// while live/in-flight and never calls `destroy()` on caller-owned textures.
    ///
    /// # Color space & alpha convention
    /// - **Alpha**: [`SurfaceRenderer`] expects **straight (unpremultiplied) alpha** in `texture`
    ///   and premultiplies `rgb * a` in the blend target's color space before compositing with
    ///   `PREMULTIPLIED_ALPHA_BLENDING`. Opaque canvases (`alpha == 1.0`) match both conventions.
    /// - **sRGB transfer**: `Rgba8UnormSrgb` and `Bgra8UnormSrgb` textures are linearized in
    ///   hardware when sampled; Rune normalizes their effective shader transfer to
    ///   [`Transfer::Linear`] to prevent double-gamma decoding while still applying `color.gamut`
    ///   transforms, and rejects non-sRGB transfer curves (`Bt709`, `Pq`, `Hlg`) on `*-srgb`
    ///   formats. Non-sRGB `Rgba8Unorm`, `Bgra8Unorm`, and `Rgba16Float` textures apply
    ///   `color.transfer` in the shader.
    pub fn push_gpu_texture(
        &self,
        texture: rune_gpu::Texture,
        color: ColorInfo,
        frame_id: u64,
    ) -> Result<(), String> {
        self.push_gpu_texture_oriented(texture, color, frame_id, Orient::UP)
    }

    /// Like [`Self::push_gpu_texture`], turning or flipping the texture with `orient` while
    /// sampling. Placement uses `orient.upright([texture.width(), texture.height()])`; see
    /// [`Orient`].
    pub fn push_gpu_texture_oriented(
        &self,
        texture: rune_gpu::Texture,
        color: ColorInfo,
        frame_id: u64,
        orient: Orient,
    ) -> Result<(), String> {
        self.push_gpu_texture_inner(texture, color, frame_id, orient, None)
    }

    /// Like [`Self::push_gpu_texture`], invoking `on_release` strictly once when Rune drops its
    /// last reference to this published frame (after GPU completion, superseding push,
    /// [`Self::clear`], surface drop, or immediately on validation error), strictly after the
    /// frame's cloned `rune_gpu::Texture` handle drops.
    pub fn push_gpu_texture_on_release(
        &self,
        texture: rune_gpu::Texture,
        color: ColorInfo,
        frame_id: u64,
        on_release: impl FnOnce() + Send + 'static,
    ) -> Result<(), String> {
        self.push_gpu_texture_oriented_on_release(texture, color, frame_id, Orient::UP, on_release)
    }

    /// Like [`Self::push_gpu_texture_on_release`], turning or flipping the texture with `orient`
    /// while sampling.
    pub fn push_gpu_texture_oriented_on_release(
        &self,
        texture: rune_gpu::Texture,
        color: ColorInfo,
        frame_id: u64,
        orient: Orient,
        on_release: impl FnOnce() + Send + 'static,
    ) -> Result<(), String> {
        let guard = Arc::new(release::ReleaseGuard::new(on_release));
        self.push_gpu_texture_inner(texture, color, frame_id, orient, Some(guard))
    }
}
