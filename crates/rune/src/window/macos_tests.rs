use std::time::Duration;

use std::cell::Cell;

use super::{
    MacCpuPacing, defers_intel_macos, frame_interval, next_cpu_pacing, should_skip_prewarm,
    should_skip_prewarm_lazy,
};
use crate::gpu::fallback::Policy;
use crate::window::CpuFirst;

#[test]
fn macos_frame_interval_clamps_monitor_refresh_rate() {
    // Missing refresh defaults to 60 Hz (~16.67 ms).
    let default = frame_interval(None);
    assert!((default.as_secs_f64() - 1.0 / 60.0).abs() < 1e-6);

    // 120 Hz ProMotion (~8.33 ms).
    let pro = frame_interval(Some(120_000));
    assert!((pro.as_secs_f64() - 1.0 / 120.0).abs() < 1e-6);

    // Sub-24 Hz clamps up to 24 Hz (~41.67 ms).
    let low = frame_interval(Some(1_000));
    assert!((low.as_secs_f64() - 1.0 / 24.0).abs() < 1e-6);

    // Above-480 Hz clamps down to 480 Hz (~2.08 ms).
    let high = frame_interval(Some(1_000_000));
    assert!((high.as_secs_f64() - 1.0 / 480.0).abs() < 1e-6);
    assert!(high >= Duration::from_millis(2));
}

#[test]
fn macos_prewarm_is_skipped_when_opening_on_cpu() {
    // With a Metal device under Auto and Gpu, GPU prewarm stays enabled.
    for mode in [CpuFirst::Auto, CpuFirst::Gpu] {
        assert!(!should_skip_prewarm(mode, Policy::Automatic, true), "{mode:?} metal");
        assert!(!should_skip_prewarm(mode, Policy::Pinned, true), "{mode:?} pinned metal");
        // Without Metal under Policy::Automatic, fall back gracefully to CPU and skip prewarm.
        assert!(should_skip_prewarm(mode, Policy::Automatic, false), "{mode:?} no metal");
        // Pinned adapter keeps GPU path.
        assert!(!should_skip_prewarm(mode, Policy::Pinned, false), "{mode:?} pinned no metal");
    }

    // CpuFirst::Only skips GPU prewarm regardless of Metal presence.
    assert!(should_skip_prewarm(CpuFirst::Only, Policy::Automatic, true));
    assert!(should_skip_prewarm(CpuFirst::Only, Policy::Automatic, false));

    // CpuFirst::Off never skips GPU prewarm.
    assert!(!should_skip_prewarm(CpuFirst::Off, Policy::Automatic, true));
    assert!(!should_skip_prewarm(CpuFirst::Off, Policy::Automatic, false));
}

#[test]
fn macos_cpu_pacing_uses_backoff_only_while_visible_and_active() {
    assert_eq!(next_cpu_pacing(false, true, false), MacCpuPacing::Idle);
    assert_eq!(next_cpu_pacing(false, false, false), MacCpuPacing::Backoff);
    assert_eq!(next_cpu_pacing(false, true, true), MacCpuPacing::Backoff);
    assert_eq!(next_cpu_pacing(true, false, false), MacCpuPacing::Idle);
    assert_eq!(next_cpu_pacing(true, false, true), MacCpuPacing::Idle);
}

#[test]
fn macos_cpu_only_never_probes_metal_device() {
    let probes = Cell::new(0usize);
    let probe = |present: bool| {
        let p = &probes;
        move || {
            p.set(p.get() + 1);
            present
        }
    };

    // CpuFirst::Only skips both prewarm and opens on CPU with zero Metal device probes.
    assert!(should_skip_prewarm_lazy(CpuFirst::Only, Policy::Automatic, probe(true)));
    assert!(should_skip_prewarm_lazy(CpuFirst::Only, Policy::Pinned, probe(true)));
    assert!(CpuFirst::Only.macos_opens_on_cpu_lazy(Policy::Automatic, false, probe(true)));
    assert!(CpuFirst::Only.macos_opens_on_cpu_lazy(Policy::Pinned, false, probe(true)));
    assert!(!CpuFirst::Only.macos_opens_on_cpu_lazy(Policy::Automatic, true, probe(true)));

    // CpuFirst::Off, has_gpu = true, and Policy::Pinned also never probe Metal.
    assert!(!should_skip_prewarm_lazy(CpuFirst::Off, Policy::Automatic, probe(false)));
    assert!(!CpuFirst::Off.macos_opens_on_cpu_lazy(Policy::Automatic, false, probe(false)));
    assert!(!should_skip_prewarm_lazy(CpuFirst::Auto, Policy::Pinned, probe(false)));
    assert!(!CpuFirst::Auto.macos_opens_on_cpu_lazy(Policy::Automatic, true, probe(false)));
    assert_eq!(probes.get(), 0, "CpuFirst::Only/Off/Pinned/has_gpu must never call MTLCopyAllDevices");

    // CpuFirst::Gpu + Policy::Pinned / has_gpu also never probes Metal.
    assert!(!should_skip_prewarm_lazy(CpuFirst::Gpu, Policy::Pinned, probe(false)));
    assert!(!CpuFirst::Gpu.macos_opens_on_cpu_lazy(Policy::Automatic, true, probe(false)));
    assert_eq!(probes.get(), 0);

    // Only CpuFirst::Auto / CpuFirst::Gpu + Policy::Automatic + !has_gpu probes Metal.
    assert!(!should_skip_prewarm_lazy(CpuFirst::Auto, Policy::Automatic, probe(true)));
    assert_eq!(probes.get(), 1);
    assert!(CpuFirst::Auto.macos_opens_on_cpu_lazy(Policy::Automatic, false, probe(false)));
    assert_eq!(probes.get(), 2);
    assert!(!should_skip_prewarm_lazy(CpuFirst::Gpu, Policy::Automatic, probe(true)));
    assert_eq!(probes.get(), 3);
    assert!(CpuFirst::Gpu.macos_opens_on_cpu_lazy(Policy::Automatic, false, probe(false)));
    assert_eq!(probes.get(), 4);
}

#[cfg(target_os = "macos")]
#[test]
fn macos_gpu_surface_mode_exposes_no_cpu_painter() {
    let mut mode = super::SurfaceMode::Gpu;
    assert!(!mode.cpu_draws());
    assert!(mode.cpu_painter_mut().is_none());
}

#[test]
fn macos_intel_deferral_only_applies_to_auto_mode() {
    use crate::gpu::present_policy::{
        defer_macos_intel_for, pick_preferred_macos_metal_index, should_prefer_cpu_for_macos_gpu,
    };

    assert!(defers_intel_macos(CpuFirst::Auto));
    assert!(!defers_intel_macos(CpuFirst::Gpu));
    assert!(!defers_intel_macos(CpuFirst::Off));
    assert!(!defers_intel_macos(CpuFirst::Only));

    // Intel-only Mac: Metal exists with MTLSharedEvent, deferred only on macOS >= 13 under Auto.
    for major in [12, 13, 14, 15, 26] {
        let intel_deferred =
            should_prefer_cpu_for_macos_gpu(major, "Intel Iris Plus Graphics", false, true);
        assert_eq!(intel_deferred, major >= 13, "major={major}");
        let intel_only = |mode: CpuFirst| !(intel_deferred && defers_intel_macos(mode));
        for (env, policy, expect_cpu) in [
            (None, Policy::Automatic, major >= 13),
            (Some("auto"), Policy::Automatic, major >= 13),
            (None, Policy::Pinned, false),
            (Some("gpu"), Policy::Automatic, false),
            (Some("prefer-gpu"), Policy::Automatic, false),
            (Some("off"), Policy::Automatic, false),
            (Some("0"), Policy::Automatic, false),
            (Some("only"), Policy::Automatic, true),
        ] {
            let resolved = CpuFirst::Auto.resolve(env);
            assert_eq!(
                resolved.macos_opens_on_cpu_lazy(policy, false, || intel_only(resolved)),
                expect_cpu,
                "opens_on_cpu major={major} env={env:?} policy={policy:?}",
            );
            assert_eq!(
                should_skip_prewarm_lazy(resolved, policy, || intel_only(resolved)),
                expect_cpu,
                "skip_prewarm major={major} env={env:?} policy={policy:?}",
            );
        }

        // Explicit CpuFirst::Gpu and CpuFirst::Off stay on Metal without env overrides.
        for mode in [CpuFirst::Gpu, CpuFirst::Off] {
            assert!(!mode.macos_opens_on_cpu_lazy(Policy::Automatic, false, || intel_only(mode)));
            assert!(!should_skip_prewarm_lazy(mode, Policy::Automatic, || intel_only(mode)));
        }

        // Dual-GPU Mac (Intel + AMD Radeon Pro) keeps Metal and picks AMD on macOS >= 13 under Auto.
        let amd_deferred =
            should_prefer_cpu_for_macos_gpu(major, "AMD Radeon Pro 5500M", false, true);
        assert!(!amd_deferred, "major={major}");
        let dual_has_metal = !intel_deferred || !amd_deferred;
        assert!(!CpuFirst::Auto.macos_opens_on_cpu_lazy(Policy::Automatic, false, || dual_has_metal));
        assert!(!should_skip_prewarm_lazy(CpuFirst::Auto, Policy::Automatic, || dual_has_metal));
        let expected_idx = if major >= 13 { Some(1) } else { Some(0) };
        assert_eq!(
            pick_preferred_macos_metal_index(
                &[(true, intel_deferred), (false, amd_deferred)],
                true,
                defers_intel_macos(CpuFirst::Auto),
            ),
            expected_idx,
            "dual-GPU low-power pick major={major}",
        );

        // Apple Silicon stays on Metal under Auto.
        let apple_deferred = should_prefer_cpu_for_macos_gpu(major, "Apple M1", true, true);
        assert!(!apple_deferred, "major={major}");
        assert!(!CpuFirst::Auto.macos_opens_on_cpu_lazy(Policy::Automatic, false, || !apple_deferred));
    }

    // Keep rune-gpu's RUNE_CPU_FIRST override parser in lockstep with CpuFirst::resolve.
    for configured in [CpuFirst::Auto, CpuFirst::Gpu, CpuFirst::Off, CpuFirst::Only] {
        for env in [
            None,
            Some(""),
            Some("auto"),
            Some(" AUTO "),
            Some("gpu"),
            Some("prefer-gpu"),
            Some("off"),
            Some("0"),
            Some("only"),
            Some("1"),
            Some("bogus"),
        ] {
            assert_eq!(
                defer_macos_intel_for(defers_intel_macos(configured), env),
                defers_intel_macos(configured.resolve(env)),
                "configured={configured:?} env={env:?}",
            );
        }
    }
}

#[test]
fn macos_tablet_sample_maps_to_w3c_pen_telemetry_and_flips_cocoa_y_tilt() {
    use winit::platform::macos::{MacosPointerSample, MacosTabletSample};

    assert_eq!(super::macos_pointer_sample_to_telemetry(MacosPointerSample::Mouse), None);

    let pen = MacosPointerSample::Pen(MacosTabletSample {
        pointer_id: 0x1234_5678,
        pressure: 0.75,
        tilt_x: 0.5,
        tilt_y: 0.25, // Cocoa +Y up -> W3C -Y (tilted away/up).
        rotation: -30.0,
        tangential_pressure: Some(-0.4),
        button_mask: 0b11,
        eraser: true,
        barrel: true,
    });
    let tel = super::macos_pointer_sample_to_telemetry(pen).expect("pen telemetry");
    assert_eq!(tel.kind, crate::PointerKind::Pen);
    assert_eq!(tel.id, 0x1234_5678);
    let m = tel.metrics.expect("pen metrics");
    assert_eq!(m.pressure, Some(0.75));
    assert!((m.tilt_x - 45.0).abs() < 1e-4);
    assert!((m.tilt_y - (-22.5)).abs() < 1e-4);
    assert!((m.twist - 330.0).abs() < 1e-4);
    assert_eq!(m.tangential_pressure, Some(-0.4));
    assert!(m.eraser);
    assert!(m.barrel);

    // Non-finite and out-of-range inputs are sanitized cleanly.
    let bad = MacosPointerSample::Pen(MacosTabletSample {
        pointer_id: 9,
        pressure: 2.5,
        tilt_x: f32::NAN,
        tilt_y: -2.0,
        rotation: f32::INFINITY,
        tangential_pressure: Some(f32::NAN),
        button_mask: 0,
        eraser: false,
        barrel: false,
    });
    let bad_tel = super::macos_pointer_sample_to_telemetry(bad).expect("sanitized pen telemetry");
    let bm = bad_tel.metrics.expect("metrics");
    assert_eq!(bm.pressure, Some(1.0));
    assert_eq!(bm.tilt_x, 0.0);
    assert_eq!(bm.tilt_y, 90.0);
    assert_eq!(bm.twist, 0.0);
    assert_eq!(bm.tangential_pressure, None);
}

#[test]
fn macos_tablet_telemetry_preserves_all_button_ids_and_stationary_metrics_updates() {
    use crate::{Cx, Drag, El, Env, Phase, PointerButton, PointerKind, PointerMetrics, Runtime, el};
    use winit::platform::macos::{MacosPointerSample, MacosTabletSample};

    #[derive(Default)]
    struct State {
        moves: Vec<(PointerKind, Option<PointerMetrics>)>,
        drags: Vec<(PointerButton, Phase, PointerKind, Option<PointerMetrics>)>,
    }

    fn view(_: &State, _: &mut Cx<State>) -> El {
        el().size(200.0, 200.0)
            .pointer_buttons([
                PointerButton::Secondary,
                PointerButton::Middle,
                PointerButton::Back,
                PointerButton::Forward,
                PointerButton::Other(5),
            ])
            .on_pointer_move_local(|s: &mut State, p, _| {
                s.moves.push((p.pointer_kind(), p.metrics()));
            })
            .on_drag(|s: &mut State, d: &mut Drag, tx| {
                s.drags.push((tx.button(), d.phase, d.pointer_kind(), d.metrics()));
            })
    }

    let mut rt = Runtime::new(State::default(), view, (200.0, 200.0), Env::new(true, 1.0));
    rt.frame(0.0);

    // 1. Hover move with pen telemetry, then stationary barrel-button toggle at same (x, y).
    let hover1 = super::macos_pointer_sample_to_telemetry(MacosPointerSample::Pen(
        MacosTabletSample {
            pointer_id: 7,
            pressure: 0.0,
            tilt_x: 0.1,
            tilt_y: -0.2,
            rotation: 15.0,
            tangential_pressure: None,
            button_mask: 0,
            eraser: false,
            barrel: false,
        },
    ))
    .unwrap();
    let hover2 = super::macos_pointer_sample_to_telemetry(MacosPointerSample::Pen(
        MacosTabletSample {
            pointer_id: 7,
            pressure: 0.0,
            tilt_x: 0.1,
            tilt_y: -0.2,
            rotation: 15.0,
            tangential_pressure: None,
            button_mask: 0x2,
            eraser: false,
            barrel: true,
        },
    ))
    .unwrap();

    let prev = rt.core_mut().replace_pointer_telemetry(Some(hover1));
    rt.pointer_move(60.0, 60.0);
    let _ = rt.core_mut().replace_pointer_telemetry(Some(hover2));
    rt.pointer_move(60.0, 60.0);
    let _ = rt.core_mut().replace_pointer_telemetry(prev);
    rt.frame(1.0 / 60.0);

    assert_eq!(rt.state.moves.len(), 2, "stationary barrel change must not be coalesced");
    assert_eq!(rt.state.moves[0].0, PointerKind::Pen);
    assert!(!rt.state.moves[0].1.unwrap().barrel);
    assert!(rt.state.moves[1].1.unwrap().barrel);

    // 2. Every mouse/pen button ID is preserved alongside Pen telemetry.
    let buttons = [
        PointerButton::Primary,
        PointerButton::Secondary,
        PointerButton::Middle,
        PointerButton::Back,
        PointerButton::Forward,
        PointerButton::Other(5),
        PointerButton::Other(9),
    ];
    for (idx, &btn) in buttons.iter().enumerate() {
        rt.state.drags.clear();
        let sample = super::macos_pointer_sample_to_telemetry(MacosPointerSample::Pen(
            MacosTabletSample {
                pointer_id: 7,
                pressure: 0.5,
                tilt_x: 0.0,
                tilt_y: 0.0,
                rotation: 0.0,
                tangential_pressure: None,
                button_mask: 0x1,
                eraser: idx == 0,
                barrel: btn == PointerButton::Secondary,
            },
        ))
        .unwrap();
        let prev = rt.core_mut().replace_pointer_telemetry(Some(sample));
        match btn {
            PointerButton::Primary => {
                rt.pointer_down(80.0, 80.0);
                rt.pointer_up(80.0, 80.0);
            }
            PointerButton::Secondary => {
                rt.secondary_down(80.0, 80.0);
                rt.secondary_up(80.0, 80.0);
            }
            other => {
                rt.button_down(80.0, 80.0, other);
                rt.button_up(80.0, 80.0, other);
            }
        }
        let _ = rt.core_mut().replace_pointer_telemetry(prev);
        rt.frame((idx as f64 + 2.0) / 60.0);

        assert!(
            rt.state.drags.iter().any(|(b, phase, kind, m)| {
                *b == btn && *phase == Phase::Down && *kind == PointerKind::Pen && m.is_some()
            }),
            "expected Down drag for {btn:?}, got {:?}",
            rt.state.drags
        );
    }
}
