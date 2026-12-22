import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

Future<void> openDeviceSettings(BuildContext context) async {
  try {
    await const MethodChannel('kemet/device_settings')
        .invokeMethod<void>('open');
  } on PlatformException {
    if (context.mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Open your device Settings and allow Kemet access.'),
        ),
      );
    }
  } on MissingPluginException {
    if (context.mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Open your device Settings and allow Kemet access.'),
        ),
      );
    }
  }
}
