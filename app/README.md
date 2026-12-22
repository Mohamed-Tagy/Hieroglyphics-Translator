# Kemet

Flutter demo for Android and iOS. Uses feature-based MVVM, Figma-bundled artwork, Inter and Manrope.
The app identifies Gardiner signs through the Windows recognition server.

```sh
flutter pub get
flutter run
```

Enter the Windows server LAN address (for example, http://192.168.1.10:8000) in Settings, then choose Test Connection.
The saved address takes priority over an optional `--dart-define=BACKEND_URL=...` and the platform development default.
The app checks /health and /models before submitting photos. Only actual server responses are displayed.

Android debug builds permit local HTTP for the demo. iOS declares local network access and camera/photo permissions.
The Figma examples are bundled artwork used as image inputs; recognition still requires an available server.
The actual backend response and physical-device camera behavior require a running Windows backend and phone.

Inter and Manrope are licensed under the SIL Open Font License; license texts are in assets/fonts/.
Museum artwork and captions are provided in the KEMET Figma design.
