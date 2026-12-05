# android-fold-probe

Minimal Kotlin + Jetpack Compose proof-of-concept for a fold-hinge driven paper scene.

This repo target is quick first-run validation on a physical Galaxy Fold6 (or foldable running the same hinge API). The README intentionally focuses on what to do to get useful signal, not on code changes.

## What’s in this module

- Android module: `android-fold-probe`
- Compose UI in `MainActivity`:
  - warm tabletop scene
  - centered paper rectangle with fold-like transform
  - status block with:
    - current angle
    - baseline angle
    - fold phase
    - window posture text
    - sensor availability status
- Inputs used by the app:
  - `SensorManager` → `Sensor.TYPE_HINGE_ANGLE`
  - `WindowInfoTracker` → `WindowLayoutInfo` / `FoldingFeature`
- State logic:
  - first sampled angle is captured as baseline open angle
  - `Preview` after meaningful close past threshold
  - `Committed` after reopen from meaningful close

## First physical-run checklist (Android Studio)

### 1) Open and sync

1. Open Android Studio.
2. **Open** this folder:
   `/Users/monroe/Developer/Scratch/paper plane/android-fold-probe`
3. Wait for Gradle sync. If prompted:
   - apply recommended plugin/SDK updates
   - re-sync
4. Confirm **Run/Debug Configurations** has:
   - module: `app`
   - build variant: `debug`
5. Keep USB debugging on for the Fold6 and unlock it.

### 2) Select/prepare device

1. Connect Fold6 with a USB-C cable.
2. Confirm it appears in Android Studio as:
   - your expected device name/model
   - not an emulator
3. On Fold6, keep these physical checks in place before launch:
   - outer shell is unfolded enough to expose a full screen UI (roughly the default app posture)
   - screen brightness is enough for quick visual checks
   - no screen-lock overlays/always-on cover mode on launch path

### 3) Run and observe

1. Click **Run** on the `app` configuration.
2. Verify install succeeds and app lands on device.
3. First frame expectation:
   - warm background
   - central paper block
   - status block at bottom
4. Wait 2–3 seconds; baseline open angle is captured on first stable sensor sample.

## Fold6 inner-display checks

Use this when validating both outer and inner display behavior.

- Fold to inner display position and ensure the same activity stays visible long enough to capture posture + angle text.
- Confirm app remains readable after transition (no immediate relaunch/crash).
- In inner display test, record whether the status block updates at all during fold movement.
- Confirm fold and reopen movement does not lock the display (if it does, record that condition separately).
- Confirm whether the app remains on-screen for at least one full cycle:
  - `Open` baseline sample
  - `Preview`
  - reopen to `Committed` or `Open`

## Expected hinge sensor/posture states

These are runtime observations (not static constants). Fold6 ranges vary by firmware, but typical behavior is:

- `Fold sensor unavailable`:
  - status line: **`Hinge sensor: unavailable (TYPE_HINGE_ANGLE)`**
  - hinge angle may stay blank (`—`)
  - state machine cannot drive transitions
- `Hinge sensor active`:
  - status line: **`Hinge sensor: active`**
  - open: large hinge angle near fully-open posture
  - folding: angle decreases when folding inward
  - unfolding: angle increases again
- `Window posture` text examples:
  - `no folding feature from WindowManager`
  - `flat | orientation: vertical | separator: yes`
  - `half-open | orientation: vertical | separator: yes`
  - `separating | orientation: vertical | separator: yes`

Expected phase behavior:

- `Open`: default after launch, baseline not yet exceeded
- `Preview`: trigger when `closedDelta >= 14°`
- `Committed`: trigger only after:
  - `closedDelta >= 36°` while in Preview, then
  - reopen near enough to open

If `Preview` immediately drops back to `Open`:
- fold depth may not have crossed the meaningful threshold, or
- there is significant baseline drift.

## Failure-mode interpretation

### Sensor missing / unavailable

- Symptom: status shows `Hinge sensor: unavailable (TYPE_HINGE_ANGLE)`, angle fields blank.
- Interpretation: the device/firmware path is not exposing hinge angle via this API at runtime.
- Next step:
  - note build number and OneUI version
  - run optional diagnostic script (below)
  - send logs and pose this as platform/firmware availability issue, not UI code issue.

### Posture present but angle flatlines

- Symptom: `Window posture` updates, but angle does not move while folding physically.
- Interpretation: sensor event path is not delivering updates or has permissions/hal constraints.
- Next step:
  - confirm USB mode is stable and app is foreground
  - report whether angle ever changed on reopen

### Preview/Committed transitions are incorrect

- Symptom: no `Preview`, or `Committed` without a clear close/reopen cycle.
- Interpretation: baseline capture point differs from your expected open posture.
- Next step:
  - restart app at a stable open baseline
  - repeat fold in a single clear cycle
  - share transition timeline with exact angle values

### App restarts when folding

- Symptom: app exits/crashes during fold motion.
- Interpretation: lifecycle + folding lifecycle changes are likely interacting with process/backgrounding.
- Next step:
  - capture crash section from logcat with time window around fold events
  - include if any `Window`/sensor stack traces appear

## What to report back after first run

Please include these items in your first report (short + exact):

1. Device model + Android + build (example: Fold6 + version).
2. Whether run was outer or inner display first.
3. Starting posture and `Window posture` text shown on initial frame.
4. Full sequence of observed transitions with angles, e.g.
   - `Open (baseline 174.2°)`
   - `Preview (current 155.9°)`
   - `Committed (min 123.4° and reopen)`
5. Whether `sensorStatus` was `active`, `locating...`, or `unavailable`.
6. Last 15 lines of filtered logcat around first fold event (if available).
7. One line on whether `FoldFeature` text matched physical fold state.

## Optional helper script (not required for normal use)

`scripts/fold6-runbook-diagnostics.sh` is intentionally tiny and non-invasive:

- collects only `adb` read-only info
- filters likely fold/hinge related runtime lines from logcat
- can be redirected to a file

Usage:

```bash
chmod +x scripts/fold6-runbook-diagnostics.sh
scripts/fold6-runbook-diagnostics.sh [package] [log_lines] [output_file]
```

Examples:

```bash
./scripts/fold6-runbook-diagnostics.sh
./scripts/fold6-runbook-diagnostics.sh space.monroe.paperfoldprobe 120 /tmp/fold6-diagnostics.log
```

If you do not pass arguments, it defaults to:
- package: `space.monroe.paperfoldprobe`
- log lines: `120`

## Release

`.github/workflows/release.yml` at the repo root builds, signs and checks the release APK through the shared workflow in StoneHub/fdroid. Tag a commit `android-vX.Y.Z` equal to `versionName`, with a higher `versionCode`, to publish it as a GitHub release for Monroe's F-Droid repo. The listing text is in `fastlane/metadata/android/` at the repo root. A local `assembleRelease` is unsigned.

## Notes

- This is intentionally lightweight; no app redesign, test suite, or dependency hardening is introduced here.
- Runbook changes only; no app source, Gradle files, resources, or web files were edited.
