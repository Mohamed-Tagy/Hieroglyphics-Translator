# Kemet

Flutter demo for Android and iOS. The feature folders follow MVVM: model, view and view_model. The connection feature is implemented, with recognition and results reserved for the Figma design.

Run from this directory:

```sh
flutter pub get
flutter run
```

Enter the Windows server's LAN address (for example, http://192.168.1.10:8000) then choose Save & test. The saved address takes priority over an optional `--dart-define=BACKEND_URL=...` and the platform development default. The connection test uses /health and /models. The sample address is a placeholder.

Android debug builds permit local HTTP for the demo. iOS declares local network access. Live device verification is pending.
