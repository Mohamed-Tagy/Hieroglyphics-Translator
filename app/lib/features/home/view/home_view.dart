import 'package:material_ui/material_ui.dart';

import '../../../core/theme/kemet_theme.dart';
import '../../../core/widgets/kemet_widgets.dart';
import '../../connection/model/server_status.dart';
import '../../connection/view_model/connection_view_model.dart';
import '../../recognition/model/recognition.dart';
import '../../recognition/view_model/recognition_view_model.dart';

class HomeView extends StatelessWidget {
  const HomeView({
    super.key,
    required this.connection,
    required this.recognition,
    required this.onCamera,
    required this.onGallery,
    required this.onSettings,
    required this.onExample,
  });
  final ConnectionViewModel connection;
  final RecognitionViewModel recognition;
  final VoidCallback onCamera, onGallery, onSettings;
  final void Function(String asset, RecognitionMode mode, String source)
  onExample;

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: Listenable.merge([connection, recognition]),
    builder: (context, _) {
      final crop = recognition.mode == RecognitionMode.crop;
      return ListView(
        padding: const EdgeInsets.fromLTRB(24, 4, 24, 12),
        children: [
          Row(
            children: [
              const Expanded(
                child: Align(
                  alignment: Alignment.centerLeft,
                  child: FittedBox(fit: BoxFit.scaleDown, child: KemetBrand()),
                ),
              ),
              const SizedBox(width: 8),
              GestureDetector(
                onTap: onSettings,
                child: ConnectionPill(
                  connected: connection.status?.health.cropReady ?? false,
                  checking: connection.isChecking,
                  degraded:
                      connection.status?.health.status == HealthStatus.degraded,
                ),
              ),
              const SizedBox(width: 8),
              IconButton(
                onPressed: onSettings,
                tooltip: 'Settings',
                style: IconButton.styleFrom(
                  backgroundColor: KemetColors.control,
                  minimumSize: const Size(47, 47),
                ),
                icon: glyphIcon('4a2fbe53019c5028.svg'),
              ),
            ],
          ),
          eyebrow('Field Guide    /    01'),
          const SizedBox(height: 8),
          heading('Explore ancient\ninscriptions.', size: 36),
          const SizedBox(height: 10),
          KemetPhoto(
            asset: crop ? KemetAssets.glyph : KemetAssets.hero,
            height: 211,
            child: Stack(
              fit: StackFit.expand,
              children: [
                const DecoratedBox(
                  decoration: BoxDecoration(
                    gradient: LinearGradient(
                      begin: Alignment.topCenter,
                      end: Alignment.bottomCenter,
                      colors: [Colors.transparent, Color(0xB3101415)],
                      stops: [.45, 1],
                    ),
                  ),
                ),
                Positioned(
                  left: 16,
                  bottom: 16,
                  right: 16,
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.end,
                    children: [
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              crop
                                  ? 'SIGN STUDY  /  G17'
                                  : 'OBJECT STUDY  /  01',
                              style: const TextStyle(
                                color: Color(0xFFE3D4B9),
                                fontSize: 11,
                                letterSpacing: 1.4,
                              ),
                            ),
                            Text(
                              crop ? 'Owl sign' : 'Stela of Ptahmose',
                              style: const TextStyle(
                                color: Colors.white,
                                fontSize: 17,
                                fontWeight: FontWeight.w500,
                              ),
                            ),
                          ],
                        ),
                      ),
                      IconButton(
                        onPressed: onCamera,
                        tooltip: 'Open camera',
                        style: IconButton.styleFrom(
                          backgroundColor: KemetColors.camera.withValues(
                            alpha: .7,
                          ),
                        ),
                        icon: glyphIcon(
                          'cf50914156bd4a5a.svg',
                          color: Colors.white,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 8),
          KemetButton(
            crop ? 'Scan a Single Glyph' : 'Scan an Inscription',
            onPressed: onCamera,
          ),
          const SizedBox(height: 8),
          KemetButton(
            'Choose from Gallery',
            secondary: true,
            onPressed: onGallery,
          ),
          const SizedBox(height: 8),
          ModeControl(mode: recognition.mode, onChanged: recognition.setMode),
          const SizedBox(height: 10),
          Row(
            children: [
              Expanded(child: heading('Try an example')),
              const SizedBox(width: 6),
              eyebrow('On device'),
            ],
          ),
          const SizedBox(height: 8),
          Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              for (final (asset, name, mode) in [
                (KemetAssets.page, 'Carved stone', RecognitionMode.page),
                (KemetAssets.painted, 'Illustrated', RecognitionMode.page),
                (KemetAssets.glyph, 'Single sign', RecognitionMode.crop),
              ])
                Expanded(
                  child: Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 3),
                    child: InkWell(
                      onTap: () => onExample(asset, mode, name),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          KemetPhoto(asset: asset, height: 56, radius: 10),
                          const SizedBox(height: 4),
                          caption(name),
                        ],
                      ),
                    ),
                  ),
                ),
            ],
          ),
        ],
      );
    },
  );
}

class KemetNavigation extends StatelessWidget {
  const KemetNavigation({
    super.key,
    required this.settings,
    required this.onHome,
    required this.onScan,
    required this.onSettings,
  });
  final bool settings;
  final VoidCallback onHome, onScan, onSettings;

  @override
  Widget build(BuildContext context) => SafeArea(
    top: false,
    child: Container(
      height: 64,
      margin: const EdgeInsets.fromLTRB(24, 4, 24, 12),
      padding: const EdgeInsets.all(6),
      decoration: BoxDecoration(
        color: Colors.white.withValues(alpha: .86),
        borderRadius: BorderRadius.circular(32),
        boxShadow: const [
          BoxShadow(
            color: Color(0x191C2326),
            blurRadius: 18,
            offset: Offset(0, 6),
          ),
        ],
      ),
      child: Row(
        children: [
          _item(
            'Home',
            settings ? '2c557579b4d794cf.svg' : 'd6603e70b9ba088a.svg',
            onHome,
            !settings,
          ),
          const SizedBox(width: 4),
          _item('Scan', '98f45962d07c63ff.svg', onScan, false, scan: true),
          const SizedBox(width: 4),
          _item(
            'Settings',
            settings ? '68561116dc3c23de.svg' : '31d1c323f3741164.svg',
            onSettings,
            settings,
          ),
        ],
      ),
    ),
  );

  Widget _item(
    String label,
    String icon,
    VoidCallback onTap,
    bool active, {
    bool scan = false,
  }) => Expanded(
    child: InkWell(
      onTap: onTap,
      borderRadius: BorderRadius.circular(28),
      child: Container(
        decoration: BoxDecoration(
          color: scan
              ? KemetColors.ink
              : active
              ? KemetColors.control
              : Colors.transparent,
          borderRadius: BorderRadius.circular(28),
        ),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            glyphIcon(icon, size: 19),
            const SizedBox(height: 2),
            Text(
              label,
              style: TextStyle(
                fontSize: 12,
                color: scan
                    ? Colors.white
                    : active
                    ? KemetColors.nile
                    : KemetColors.muted,
              ),
            ),
          ],
        ),
      ),
    ),
  );
}
