# Freeform Crease Engine Direction

This prototype should move away from direct grid warping. The long-term model is:

1. Touch creates a crease candidate in 2D material space.
2. The sheet topology is split along that crease.
3. Crease edges become first-class hinge constraints.
4. A solver enforces paper constraints around the committed crease.
5. Rendering makes top, bottom, rim, and crease layers readable.

## Milestone 2 Scope

- Material-space sheet mesh with UV coordinates.
- Top, bottom, rim, and crease render layers.
- Dynamic crease preview in material space.
- Crease commitment as topology, not only vertex displacement.
- XPBD distance constraints for stretch resistance.
- XPBD hinge constraints for panel bending and active crease fold angles.
- Scoped moving-side collision against stationary-side triangles.
- FOLD subset export:
  - `vertices_coords`
  - `edges_vertices`
  - `edges_assignment`
  - `edges_foldAngle`
  - `faces_vertices`
  - `faceOrders`
  - `file_frames`

## Current Nested-Fold Vertical Slice

The active app now uses persistent convex material panels and ordered rigid hinges:

- Each committed crease splits one selected panel into two durable child panels.
- Existing hinge membership is inherited by later child panels, so a nested fold travels
  rigidly when an older hinge is reopened.
- Every hinge keeps `currentAngle`, `restAngle`, and crease strength separately.
- Raycasts hit the currently rendered panels and return their material coordinates; there
  is no longer a permanently flat invisible interaction sheet.
- A saved crease can be selected and scrubbed continuously from open through partially
  folded to flat. The controlled subassembly is tinted green.
- Document snapshots back new creases, crease presses, hinge changes, open, and undo.

This is deliberately a nested-fold milestone, not a general origami solver. A new crease
splits one convex panel and may terminate at an older hinge, but it does not cross that
hinge or silently include coincident layers. Crossing creases, explicit top-flap versus
whole-stack selection, reverse-side working faces, layer order, collision, and physically
incompatible crease feedback remain later gates.

The acceptance proof is: create and press crease one, open it, create and press crease two
inside one child panel, select crease one, and scrub it to about 50 percent. Crease two and
its folded child must travel rigidly with crease one while both crease records remain saved.

## Research Anchors

- Amanda Ghassaei Origami Simulator: bar-and-hinge WebGL reference.
- Position Based Dynamics / XPBD: direct manipulation, stretch/bending/collision constraints.
- FOLD format: mesh, crease assignment, fold angle, and layer-order storage.
