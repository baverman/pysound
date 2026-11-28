# SUI readiness report

## Scope

This report compares SUI only with the CustomTkinter and Tk capabilities currently used by `pysound/gui/`. It does not list general UI toolkit features or application integration work.

## Already available in SUI

SUI already provides equivalents for the main UI primitives used by PySound:

- Main application event loop
- Multiple windows
- Frames and nested content
- Labels and buttons
- Horizontal and vertical sliders
- Knobs
- Segmented selectors
- Keyboard and pointer events
- Display scaling
- Grid, horizontal, and vertical layout
- Custom Cairo drawing
- Theme colors and fonts
- Window resize handling
- Window destruction through `SdlWindow.close()`
- Cancellable one-shot and recurring callbacks
- Window move, resize, set_geometry, and position queries
- Cancellable window close request events
- Owned secondary windows through `create_window(..., owner=...)`

These capabilities cover the controls and layouts used by the current PySound examples.

## Missing capabilities

### Content-driven initial window size

The CTK main window obtains its initial size from the packed widget tree. SUI requires an explicit window size when the root widget is supplied.

SUI needs a way to size a window from the preferred size of its root widget.

## Required work

1. Support sizing a window from root preferred size.
