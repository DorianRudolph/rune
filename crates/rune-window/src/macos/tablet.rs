//! macOS AppKit tablet telemetry (`tabletProximity:`, `tabletPoint:`, `NSEventSubtype::TabletPoint`)
//! and scoped per-event pointer sample delivery on the main thread.

#![allow(unsafe_code)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use rune_objc::app_kit::{NSEvent, NSEventSubtype, NSEventType};
use rune_objc::{BOOL, NSPoint, NSUInteger, from_objc_bool, msg_send};

use crate::event::MouseButton;
use crate::platform::macos::{MacosPointerSample, MacosTabletSample};

/// AppKit `NSPointingDeviceType` raw discriminants (`NSEvent.h`).
#[cfg(test)]
pub(crate) const POINTING_DEVICE_UNKNOWN: usize = 0;
#[cfg(test)]
pub(crate) const POINTING_DEVICE_PEN: usize = 1;
pub(crate) const POINTING_DEVICE_CURSOR: usize = 2;
pub(crate) const POINTING_DEVICE_ERASER: usize = 3;

/// AppKit `NSEventButtonMask` raw bit flags (`NSEvent.h`).
#[cfg(test)]
pub(crate) const PEN_TIP_MASK: u32 = 1 << 0;
pub(crate) const PEN_LOWER_SIDE_MASK: u32 = 1 << 1;
pub(crate) const PEN_UPPER_SIDE_MASK: u32 = 1 << 2;

/// Parsed fields of an AppKit tablet proximity event (`NSEventType::TabletProximity` or
/// `NSEventSubtype::TabletProximity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RawProximityEvent {
    pub(crate) entering: bool,
    pub(crate) pointing_device_type: usize,
    pub(crate) device_id: usize,
    pub(crate) unique_id: u64,
}

impl RawProximityEvent {
    #[inline]
    pub(crate) const fn is_eraser(self) -> bool {
        self.pointing_device_type == POINTING_DEVICE_ERASER
    }

    #[inline]
    pub(crate) const fn is_cursor_puck(self) -> bool {
        self.pointing_device_type == POINTING_DEVICE_CURSOR
    }

    #[inline]
    pub(crate) const fn pointer_id(self) -> u64 {
        if self.unique_id != 0 {
            self.unique_id
        } else {
            self.device_id as u64
        }
    }
}

/// Parsed fields of an AppKit tablet point payload (`NSEventType::TabletPoint` or a mouse event
/// carrying `NSEventSubtype::TabletPoint`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RawTabletPointEvent {
    pub(crate) device_id: usize,
    pub(crate) pressure: f32,
    pub(crate) tilt_x: f32,
    pub(crate) tilt_y: f32,
    pub(crate) rotation: f32,
    pub(crate) tangential_pressure: f32,
    pub(crate) button_mask: u32,
    pub(crate) right_button_pressed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActiveProximity {
    pointing_device_type: usize,
    device_id: usize,
    unique_id: u64,
}

/// Pure-Rust proximity table mapping AppKit tablet `deviceID`s to active `pointingDeviceType`
/// (`Pen`, `Eraser`, `Cursor`, `Unknown`) and stable `uniqueID`.
#[derive(Debug, Default)]
pub(crate) struct TabletProximityTracker {
    devices: HashMap<usize, ActiveProximity>,
    last_active: Option<ActiveProximity>,
}

impl TabletProximityTracker {
    pub(crate) fn record(&mut self, ev: RawProximityEvent) {
        if ev.entering {
            let entry = ActiveProximity {
                pointing_device_type: ev.pointing_device_type,
                device_id: ev.device_id,
                unique_id: ev.unique_id,
            };
            self.devices.insert(ev.device_id, entry);
            self.last_active = Some(entry);
        } else {
            self.devices.remove(&ev.device_id);
            if self.last_active.is_some_and(|last| last.device_id == ev.device_id) {
                self.last_active = self.devices.values().copied().next();
            }
        }
    }

    fn lookup(&self, device_id: usize) -> Option<ActiveProximity> {
        self.devices
            .get(&device_id)
            .copied()
            .or_else(|| (device_id == 0).then_some(self.last_active).flatten())
    }

    /// Combines a tablet point payload with tracked proximity state into a [`MacosPointerSample`].
    pub(crate) fn resolve_point(&self, raw: RawTabletPointEvent) -> MacosPointerSample {
        let prox = self.lookup(raw.device_id);
        if prox.is_some_and(|p| p.pointing_device_type == POINTING_DEVICE_CURSOR) {
            return MacosPointerSample::Mouse;
        }
        let pointer_id = prox
            .map(|p| if p.unique_id != 0 { p.unique_id } else { p.device_id as u64 })
            .unwrap_or(raw.device_id as u64);
        let eraser = prox.is_some_and(|p| p.pointing_device_type == POINTING_DEVICE_ERASER);
        let lower_side = (raw.button_mask & PEN_LOWER_SIDE_MASK) != 0;
        let upper_side = (raw.button_mask & PEN_UPPER_SIDE_MASK) != 0;
        // Primary barrel button is AppKit's `NSEventButtonMaskPenLowerSide` (`0x2`). Fall back to
        // right-button press/drag on tablet events only when the driver did not report the upper
        // side switch (`0x4`), so dual-button pens do not conflate upper and lower switches.
        let barrel = lower_side || (raw.right_button_pressed && !upper_side);
        let tangential_pressure = (raw.tangential_pressure.is_finite() && raw.tangential_pressure != 0.0)
            .then_some(raw.tangential_pressure);

        MacosPointerSample::Pen(MacosTabletSample {
            pointer_id,
            pressure: raw.pressure,
            tilt_x: raw.tilt_x,
            tilt_y: raw.tilt_y,
            rotation: raw.rotation,
            tangential_pressure,
            button_mask: raw.button_mask,
            eraser,
            barrel,
        })
    }

    /// Builds a hover-entry [`MacosPointerSample`] for an entering proximity event (returns
    /// `None` on proximity exit or for a tablet cursor puck).
    pub(crate) fn sample_for_proximity_enter(ev: RawProximityEvent) -> Option<MacosPointerSample> {
        if !ev.entering || ev.is_cursor_puck() {
            return None;
        }
        Some(MacosPointerSample::Pen(MacosTabletSample {
            pointer_id: ev.pointer_id(),
            pressure: 0.0,
            tilt_x: 0.0,
            tilt_y: 0.0,
            rotation: 0.0,
            tangential_pressure: None,
            button_mask: 0,
            eraser: ev.is_eraser(),
            barrel: false,
        }))
    }
}

thread_local! {
    static PROXIMITY_TRACKER: RefCell<TabletProximityTracker> = RefCell::new(TabletProximityTracker::default());
    static ACTIVE_POINTER_SAMPLE: Cell<Option<MacosPointerSample>> = const { Cell::new(None) };
}

/// RAII guard scoping [`ACTIVE_POINTER_SAMPLE`] across a single dispatched pointer `WindowEvent`.
pub(crate) struct PointerSampleGuard {
    previous: Option<MacosPointerSample>,
}

impl Drop for PointerSampleGuard {
    fn drop(&mut self) {
        ACTIVE_POINTER_SAMPLE.with(|slot| slot.set(self.previous));
    }
}

/// Scopes `sample` as the active macOS pointer sample for the lifetime of the returned guard.
#[inline]
pub(crate) fn scope_pointer_sample(sample: MacosPointerSample) -> PointerSampleGuard {
    let previous = ACTIVE_POINTER_SAMPLE.with(|slot| slot.replace(Some(sample)));
    PointerSampleGuard { previous }
}

/// Returns the active macOS pointer sample paired with the currently dispatching event, if any.
#[inline]
pub(crate) fn current_pointer_sample() -> Option<MacosPointerSample> {
    ACTIVE_POINTER_SAMPLE.with(Cell::get)
}

/// Returns `true` for AppKit mouse event types on which `-[NSEvent subtype]` is valid.
#[inline]
pub(crate) const fn is_mouse_event_type(ty: NSEventType) -> bool {
    matches!(
        ty,
        NSEventType::LeftMouseDown
            | NSEventType::LeftMouseUp
            | NSEventType::RightMouseDown
            | NSEventType::RightMouseUp
            | NSEventType::OtherMouseDown
            | NSEventType::OtherMouseUp
            | NSEventType::MouseMoved
            | NSEventType::LeftMouseDragged
            | NSEventType::RightMouseDragged
            | NSEventType::OtherMouseDragged
            | NSEventType::MouseEntered
            | NSEventType::MouseExited
    )
}

/// Maps AppKit `-[NSEvent buttonNumber]` (with `NSEventType` fallback for negative values) into
/// [`MouseButton`], preserving every mouse and pen button ID (`0..=u16::MAX`).
#[inline]
pub(crate) fn mouse_button_from_number(event_type: NSEventType, button_number: isize) -> MouseButton {
    match button_number {
        0 => MouseButton::Left,
        1 => MouseButton::Right,
        2 => MouseButton::Middle,
        3 => MouseButton::Back,
        4 => MouseButton::Forward,
        n if n > 4 => MouseButton::Other(u16::try_from(n).unwrap_or(u16::MAX)),
        _ => match event_type {
            NSEventType::RightMouseDown | NSEventType::RightMouseUp => MouseButton::Right,
            NSEventType::OtherMouseDown | NSEventType::OtherMouseUp => MouseButton::Middle,
            _ => MouseButton::Left,
        },
    }
}

/// Extracts [`MouseButton`] from a live mouse button `NSEvent`, preserving all button IDs.
#[inline]
pub(crate) fn mouse_button_from_ns_event(event: &NSEvent) -> MouseButton {
    mouse_button_from_number(event.event_type(), event.button_number())
}

/// Reads AppKit tablet proximity properties from an event whose type or subtype is
/// `TabletProximity` and updates the main-thread proximity table.
///
/// # Safety
///
/// Caller must ensure `event` is a `NSEventType::TabletProximity` event or a mouse event whose
/// `subtype` is `NSEventSubtype::TabletProximity` (calling proximity selectors on other `NSEvent`
/// types raises an AppKit `NSInternalInconsistencyException`).
unsafe fn read_proximity_unchecked(event: &NSEvent) -> RawProximityEvent {
    // SAFETY: Guaranteed by caller contract (`TabletProximity` type or subtype).
    let (entering, pointing_device_type, device_id, unique_id): (BOOL, NSUInteger, NSUInteger, u64) = unsafe {
        (
            msg_send![event, isEnteringProximity],
            msg_send![event, pointingDeviceType],
            msg_send![event, deviceID],
            msg_send![event, uniqueID],
        )
    };
    RawProximityEvent {
        entering: from_objc_bool(entering),
        pointing_device_type,
        device_id,
        unique_id,
    }
}

/// Reads AppKit tablet point properties from an event whose type is `TabletPoint` or a mouse
/// event whose subtype is `TabletPoint`.
///
/// # Safety
///
/// Caller must ensure `event` is a `NSEventType::TabletPoint` event or a mouse event whose
/// `subtype` is `NSEventSubtype::TabletPoint`.
unsafe fn read_tablet_point_unchecked(event: &NSEvent, right_button_pressed: bool) -> RawTabletPointEvent {
    // SAFETY: Guaranteed by caller contract (`TabletPoint` type or subtype).
    let (device_id, pressure, tilt, rotation, tangential_pressure, button_mask): (
        NSUInteger,
        f32,
        NSPoint,
        f32,
        f32,
        NSUInteger,
    ) = unsafe {
        (
            msg_send![event, deviceID],
            msg_send![event, pressure],
            msg_send![event, tilt],
            msg_send![event, rotation],
            msg_send![event, tangentialPressure],
            msg_send![event, buttonMask],
        )
    };
    RawTabletPointEvent {
        device_id,
        pressure,
        tilt_x: tilt.x as f32,
        tilt_y: tilt.y as f32,
        rotation,
        tangential_pressure,
        button_mask: button_mask as u32,
        right_button_pressed,
    }
}

/// Records an `NSEventType::TabletProximity` event in the main-thread proximity table and returns
/// its parsed proximity payload.
pub(crate) fn record_proximity_event(event: &NSEvent) -> Option<RawProximityEvent> {
    if event.event_type() != NSEventType::TabletProximity {
        return None;
    }
    // SAFETY: Event type was just verified to be `NSEventType::TabletProximity`.
    let raw = unsafe { read_proximity_unchecked(event) };
    PROXIMITY_TRACKER.with(|tracker| tracker.borrow_mut().record(raw));
    Some(raw)
}

/// Extracts a [`MacosPointerSample`] from a standalone `NSEventType::TabletPoint` event.
pub(crate) fn sample_from_tablet_point_event(event: &NSEvent) -> Option<MacosPointerSample> {
    if event.event_type() != NSEventType::TabletPoint {
        return None;
    }
    // SAFETY: Event type was just verified to be `NSEventType::TabletPoint`.
    let raw = unsafe { read_tablet_point_unchecked(event, false) };
    Some(PROXIMITY_TRACKER.with(|tracker| tracker.borrow().resolve_point(raw)))
}

/// Extracts a [`MacosPointerSample`] from an AppKit mouse event (or returns `Mouse` safely for
/// non-mouse events such as scroll/magnify/swipe without invoking `-[NSEvent subtype]`).
pub(crate) fn sample_from_mouse_event(event: &NSEvent) -> MacosPointerSample {
    let ty = event.event_type();
    if !is_mouse_event_type(ty) {
        return MacosPointerSample::Mouse;
    }
    match event.subtype() {
        NSEventSubtype::TabletPoint => {
            let right_button_pressed =
                matches!(ty, NSEventType::RightMouseDown | NSEventType::RightMouseDragged);
            // SAFETY: `ty` is a mouse event type and `subtype` is `NSEventSubtype::TabletPoint`.
            let raw = unsafe { read_tablet_point_unchecked(event, right_button_pressed) };
            PROXIMITY_TRACKER.with(|tracker| tracker.borrow().resolve_point(raw))
        }
        NSEventSubtype::TabletProximity => {
            // SAFETY: `ty` is a mouse event type and `subtype` is `NSEventSubtype::TabletProximity`.
            let raw = unsafe { read_proximity_unchecked(event) };
            PROXIMITY_TRACKER.with(|tracker| tracker.borrow_mut().record(raw));
            MacosPointerSample::Mouse
        }
        _ => MacosPointerSample::Mouse,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proximity_tracker_tracks_pen_eraser_and_cursor_puck_per_device_id() {
        let mut tracker = TabletProximityTracker::default();

        // Pen enters proximity.
        tracker.record(RawProximityEvent {
            entering: true,
            pointing_device_type: POINTING_DEVICE_PEN,
            device_id: 7,
            unique_id: 0xDEAD_BEEF,
        });
        let sample = tracker.resolve_point(RawTabletPointEvent {
            device_id: 7,
            pressure: 0.65,
            tilt_x: 0.25,
            tilt_y: -0.5,
            rotation: 42.0,
            tangential_pressure: 0.0,
            button_mask: PEN_TIP_MASK | PEN_LOWER_SIDE_MASK,
            right_button_pressed: false,
        });
        assert_eq!(
            sample,
            MacosPointerSample::Pen(MacosTabletSample {
                pointer_id: 0xDEAD_BEEF,
                pressure: 0.65,
                tilt_x: 0.25,
                tilt_y: -0.5,
                rotation: 42.0,
                tangential_pressure: None,
                button_mask: PEN_TIP_MASK | PEN_LOWER_SIDE_MASK,
                eraser: false,
                barrel: true,
            })
        );

        // Inverted eraser enters proximity on another device_id.
        tracker.record(RawProximityEvent {
            entering: true,
            pointing_device_type: POINTING_DEVICE_ERASER,
            device_id: 8,
            unique_id: 0xCAFE_BABE,
        });
        let eraser_sample = tracker.resolve_point(RawTabletPointEvent {
            device_id: 8,
            pressure: 0.4,
            tilt_x: -0.1,
            tilt_y: 0.3,
            rotation: 180.0,
            tangential_pressure: 0.5,
            button_mask: PEN_TIP_MASK,
            right_button_pressed: false,
        });
        assert_eq!(
            eraser_sample,
            MacosPointerSample::Pen(MacosTabletSample {
                pointer_id: 0xCAFE_BABE,
                pressure: 0.4,
                tilt_x: -0.1,
                tilt_y: 0.3,
                rotation: 180.0,
                tangential_pressure: Some(0.5),
                button_mask: PEN_TIP_MASK,
                eraser: true,
                barrel: false,
            })
        );

        // Tablet cursor puck resolves to Mouse, never Pen.
        tracker.record(RawProximityEvent {
            entering: true,
            pointing_device_type: POINTING_DEVICE_CURSOR,
            device_id: 9,
            unique_id: 99,
        });
        let puck_sample = tracker.resolve_point(RawTabletPointEvent {
            device_id: 9,
            pressure: 0.0,
            tilt_x: 0.0,
            tilt_y: 0.0,
            rotation: 0.0,
            tangential_pressure: 0.0,
            button_mask: 0,
            right_button_pressed: false,
        });
        assert_eq!(puck_sample, MacosPointerSample::Mouse);

        // Unknown pointing device type resolves to non-eraser Pen with device_id fallback when unique_id == 0.
        tracker.record(RawProximityEvent {
            entering: true,
            pointing_device_type: POINTING_DEVICE_UNKNOWN,
            device_id: 11,
            unique_id: 0,
        });
        let unknown_sample = tracker.resolve_point(RawTabletPointEvent {
            device_id: 11,
            pressure: 0.3,
            tilt_x: 0.0,
            tilt_y: 0.0,
            rotation: 0.0,
            tangential_pressure: 0.0,
            button_mask: PEN_TIP_MASK,
            right_button_pressed: false,
        });
        assert!(matches!(
            unknown_sample,
            MacosPointerSample::Pen(t) if t.pointer_id == 11 && !t.eraser && !t.barrel
        ));

        // Proximity exit clears that device so subsequent point events without proximity default
        // back to non-eraser Pen with device_id fallback.
        tracker.record(RawProximityEvent {
            entering: false,
            pointing_device_type: POINTING_DEVICE_ERASER,
            device_id: 8,
            unique_id: 0xCAFE_BABE,
        });
        let after_exit = tracker.resolve_point(RawTabletPointEvent {
            device_id: 8,
            pressure: 0.2,
            tilt_x: 0.0,
            tilt_y: 0.0,
            rotation: 0.0,
            tangential_pressure: 0.0,
            button_mask: PEN_TIP_MASK,
            right_button_pressed: false,
        });
        match after_exit {
            MacosPointerSample::Pen(t) => {
                assert_eq!(t.pointer_id, 8);
                assert!(!t.eraser);
            }
            MacosPointerSample::Mouse => panic!("expected Pen sample"),
        }
    }

    #[test]
    fn upper_side_switch_does_not_masquerade_as_primary_barrel_on_right_click() {
        let tracker = TabletProximityTracker::default();
        // Upper side switch mapped to Right Click (buttonMask = 0x4): barrel stays false.
        let upper = tracker.resolve_point(RawTabletPointEvent {
            device_id: 1,
            pressure: 0.0,
            tilt_x: 0.0,
            tilt_y: 0.0,
            rotation: 0.0,
            tangential_pressure: 0.0,
            button_mask: PEN_UPPER_SIDE_MASK,
            right_button_pressed: true,
        });
        assert!(matches!(upper, MacosPointerSample::Pen(t) if !t.barrel && t.button_mask == PEN_UPPER_SIDE_MASK));

        // Driver with zeroed buttonMask on RightMouseDown still sets barrel = true.
        let fallback_right = tracker.resolve_point(RawTabletPointEvent {
            device_id: 1,
            pressure: 0.0,
            tilt_x: 0.0,
            tilt_y: 0.0,
            rotation: 0.0,
            tangential_pressure: 0.0,
            button_mask: 0,
            right_button_pressed: true,
        });
        assert!(matches!(fallback_right, MacosPointerSample::Pen(t) if t.barrel));
    }

    #[test]
    fn mouse_button_mapping_preserves_all_button_ids() {
        assert_eq!(mouse_button_from_number(NSEventType::LeftMouseDown, 0), MouseButton::Left);
        assert_eq!(mouse_button_from_number(NSEventType::RightMouseDown, 1), MouseButton::Right);
        assert_eq!(mouse_button_from_number(NSEventType::OtherMouseDown, 2), MouseButton::Middle);
        assert_eq!(mouse_button_from_number(NSEventType::OtherMouseDown, 3), MouseButton::Back);
        assert_eq!(mouse_button_from_number(NSEventType::OtherMouseDown, 4), MouseButton::Forward);
        assert_eq!(mouse_button_from_number(NSEventType::OtherMouseDown, 5), MouseButton::Other(5));
        assert_eq!(mouse_button_from_number(NSEventType::OtherMouseDown, 12), MouseButton::Other(12));
    }

    #[test]
    fn scope_pointer_sample_restores_previous_on_drop() {
        assert_eq!(current_pointer_sample(), None);
        let pen = MacosPointerSample::Pen(MacosTabletSample {
            pointer_id: 42,
            pressure: 0.8,
            tilt_x: 0.1,
            tilt_y: -0.2,
            rotation: 90.0,
            tangential_pressure: None,
            button_mask: PEN_TIP_MASK,
            eraser: false,
            barrel: false,
        });
        {
            let _outer = scope_pointer_sample(pen);
            assert_eq!(current_pointer_sample(), Some(pen));
            {
                let _inner = scope_pointer_sample(MacosPointerSample::Mouse);
                assert_eq!(current_pointer_sample(), Some(MacosPointerSample::Mouse));
            }
            assert_eq!(current_pointer_sample(), Some(pen));
        }
        assert_eq!(current_pointer_sample(), None);
    }

    #[test]
    fn only_mouse_event_types_query_subtype() {
        assert!(is_mouse_event_type(NSEventType::LeftMouseDown));
        assert!(is_mouse_event_type(NSEventType::RightMouseDragged));
        assert!(is_mouse_event_type(NSEventType::OtherMouseUp));
        assert!(is_mouse_event_type(NSEventType::MouseMoved));
        assert!(!is_mouse_event_type(NSEventType::ScrollWheel));
        assert!(!is_mouse_event_type(NSEventType::Magnify));
        assert!(!is_mouse_event_type(NSEventType::KeyDown));
        assert!(!is_mouse_event_type(NSEventType::TabletPoint));
        assert!(!is_mouse_event_type(NSEventType::TabletProximity));
    }
}
