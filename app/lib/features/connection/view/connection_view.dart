import 'package:material_ui/material_ui.dart';

import '../../../core/theme/kemet_theme.dart';
import '../../../core/widgets/kemet_widgets.dart';
import '../../recognition/model/recognition.dart';
import '../../recognition/view/recognition_view.dart';
import '../../recognition/view_model/recognition_view_model.dart';
import '../model/server_status.dart';
import '../view_model/connection_view_model.dart';

class ConnectionView extends StatefulWidget {
  const ConnectionView({
    super.key,
    required this.viewModel,
    required this.recognition,
  });
  final ConnectionViewModel viewModel;
  final RecognitionViewModel recognition;

  @override
  State<ConnectionView> createState() => _ConnectionViewState();
}

class _ConnectionViewState extends State<ConnectionView> {
  late final _controller = TextEditingController(
    text: widget.viewModel.address,
  );

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: Listenable.merge([widget.viewModel, widget.recognition]),
    builder: (context, _) {
      final model = widget.viewModel;
      final recognition = widget.recognition;
      final active = model.isActiveAddress(_controller.text);
      final check = model.checkFor(_controller.text);
      final status = check?.status;
      final failure = check?.failure;
      final checking = check?.checking ?? false;
      final stateLabel = checking
          ? 'Connecting'
          : switch (failure) {
              ConnectionFailure.invalidAddress => 'Invalid address',
              ConnectionFailure.timeout => 'Timeout',
              ConnectionFailure.disconnected => 'Disconnected',
              null => switch (status?.health.status) {
                HealthStatus.degraded => 'Limited availability',
                HealthStatus.unavailable => 'Unavailable',
                HealthStatus.ready => 'Connected',
                null => 'Untested',
              },
            };
      final connected = failure == null && (status?.health.cropReady ?? false);
      final description = checking
          ? 'Checking server health and model availability.'
          : check?.error ??
                switch (status?.health.status) {
                  HealthStatus.degraded => 'Server reachable. Some recognition options are unavailable.',
                  HealthStatus.unavailable =>
                    'Server reachable. Recognition models are unavailable.',
                  HealthStatus.ready => 'The server is reachable.',
                  null =>
                    'Test this address to check recognition availability.',
                };
      return ListView(
        padding: const EdgeInsets.fromLTRB(24, 12, 24, 8),
        children: [
          Row(
            children: [
              heading('Settings', size: 29),
              const Spacer(),
              glyphIcon('82a11c11a1ba4db7.svg', size: 30),
            ],
          ),
          const SizedBox(height: 12),
          Row(
            children: [
              Expanded(child: heading('Server Connection', size: 17)),
              const SizedBox(width: 6),
              ConnectionPill(
                connected: connected,
                checking: checking,
                degraded:
                    failure == null &&
                    status?.health.status == HealthStatus.degraded,
                label: stateLabel,
              ),
            ],
          ),
          const SizedBox(height: 8),
          TextField(
            controller: _controller,
            enabled: !model.isChecking,
            autocorrect: false,
            keyboardType: TextInputType.url,
            onChanged: (_) => setState(() {}),
            decoration: const InputDecoration(
              labelText: 'Server URL',
              hintText: 'http://192.168.1.10:8000',
            ),
            onSubmitted: model.testConnection,
          ),
          const SizedBox(height: 8),
          caption(description),
          const SizedBox(height: 4),
          caption(
            active
                ? 'Active server: ${model.address}'
                : '${status != null ? 'Tested, unsaved address' : 'Unsaved address'}. Active server: ${model.address}',
          ),
          const SizedBox(height: 8),
          Row(
            children: [
              Expanded(
                child: KemetButton(
                  'Test Connection',
                  secondary: true,
                  onPressed: model.isChecking
                      ? null
                      : () => model.testConnection(_controller.text),
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                child: KemetButton(
                  'Save',
                  onPressed: model.isChecking || active
                      ? null
                      : () => model.saveAndCheck(_controller.text),
                ),
              ),
            ],
          ),
          if (checking) const LinearProgressIndicator(),
          if (status != null) ...[
            const SizedBox(height: 8),
            caption(
              'Page recognition: ${status.health.pageReady ? 'Ready' : 'Unavailable'} · Single glyph: ${status.health.cropReady ? 'Ready' : 'Unavailable'}',
            ),
          ],
          const SizedBox(height: 10),
          heading('Recognition'),
          const SizedBox(height: 6),
          _group([
            _setting(
              'Default mode',
              recognition.mode.label,
              () => showModalBottomSheet<void>(
                context: context,
                builder: (_) => SafeArea(
                  child: Padding(
                    padding: const EdgeInsets.all(24),
                    child: ModeControl(
                      mode: recognition.mode,
                      onChanged: (mode) {
                        recognition.setMode(mode);
                        Navigator.pop(context);
                      },
                    ),
                  ),
                ),
              ),
            ),
            _setting(
              'Recognition model',
              recognition.classifier == null
                  ? 'Choose model'
                  : modelName(recognition.classifier!),
              () => Navigator.push(
                context,
                MaterialPageRoute(
                  builder: (_) => ModelSelectionView(model: recognition),
                ),
              ),
            ),
            _setting(
              'Detection method',
              recognition.detector == null
                  ? 'Choose method'
                  : modelName(recognition.detector!),
              () => Navigator.push(
                context,
                MaterialPageRoute(
                  builder: (_) => ModelSelectionView(model: recognition),
                ),
              ),
            ),
            SizedBox(
              height: 48,
              child: ListTile(
                contentPadding: const EdgeInsets.symmetric(horizontal: 12),
                title: const Text('Show bounding boxes'),
                trailing: Switch(
                  value: recognition.boxesVisible,
                  onChanged: recognition.setBoxesVisible,
                  activeThumbColor: Colors.white,
                  activeTrackColor: KemetColors.nile,
                ),
              ),
            ),
          ]),
          const SizedBox(height: 10),
          heading('About'),
          const SizedBox(height: 6),
          _group([
            _setting(
              'About KEMET',
              null,
              () => Navigator.push(
                context,
                MaterialPageRoute(builder: (_) => const AboutView()),
              ),
            ),
            _setting(
              'Recognition limitations',
              null,
              () => _info(
                context,
                'Recognition limitations',
                'The models identify individual signs using Gardiner codes. Recognition quality varies with style, damage, lighting and capture angle. Model scores do not establish accuracy.',
              ),
            ),
            _setting(
              'Data sources',
              null,
              () => _info(
                context,
                'Data sources',
                'Training and evaluation use the shared Pyramid of Unas, MMM and MEH datasets. Sign descriptions are supplied by the server from Unicode Unikemet when available.',
              ),
            ),
            _setting('App version', '1.0.0', null),
          ]),
        ],
      );
    },
  );

  Widget _group(List<Widget> items) => ClipRRect(
    borderRadius: BorderRadius.circular(16),
    child: Material(
      color: Colors.white,
      child: Column(
        children: [
          for (var i = 0; i < items.length; i++) ...[
            if (i > 0) const Divider(height: 1),
            items[i],
          ],
        ],
      ),
    ),
  );

  Widget _setting(String title, String? value, VoidCallback? onTap) => SizedBox(
    height: 48,
    child: ListTile(
      contentPadding: const EdgeInsets.symmetric(horizontal: 12),
      title: Text(title, style: const TextStyle(fontSize: 14)),
      onTap: onTap,
      trailing: value == null
          ? glyphIcon('3f9564e2722d659d.svg', size: 16)
          : caption(value),
    ),
  );

  void _info(BuildContext context, String title, String text) =>
      showDialog<void>(
        context: context,
        builder: (_) => AlertDialog(
          title: Text(title),
          content: Text(text),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(context),
              child: const Text('Close'),
            ),
          ],
        ),
      );
}

class AboutView extends StatelessWidget {
  const AboutView({super.key});
  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('About KEMET')),
    body: ScreenBody(
      actions: [
        KemetButton(
          'Back to Settings',
          secondary: true,
          onPressed: () => Navigator.pop(context),
        ),
      ],
      children: [
        KemetPhoto(
          asset: KemetAssets.painted,
          height: 165,
          child: Align(
            alignment: const Alignment(-.85, .75),
            child: glyphIcon('3f0eba9fe3c49a41.svg', size: 48),
          ),
        ),
        const SizedBox(height: 12),
        eyebrow('University Computer Vision Project'),
        const SizedBox(height: 12),
        heading('Ancient symbols.\nModern vision.', size: 30),
        const SizedBox(height: 12),
        const Text(
          'KEMET detects and identifies individual Egyptian hieroglyphic signs using Gardiner codes.',
          style: TextStyle(color: KemetColors.muted, fontSize: 15),
        ),
        const SizedBox(height: 12),
        Row(
          children: [
            for (final (name, icon) in [
              ('Capture', 'f8adc7a097998cf1.svg'),
              ('Detect', '13775667e5c41612.svg'),
              ('Identify', '98cb54aec3b8175f.svg'),
            ])
              Expanded(
                child: Container(
                  margin: const EdgeInsets.only(right: 6),
                  padding: const EdgeInsets.all(10),
                  decoration: BoxDecoration(
                    color: KemetColors.warm,
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      glyphIcon(icon),
                      const SizedBox(height: 4),
                      Text(name, style: const TextStyle(fontSize: 12)),
                    ],
                  ),
                ),
              ),
          ],
        ),
        const Divider(),
        heading('How recognition works'),
        const SizedBox(height: 10),
        const Text(
          'Take or choose an image. In Full Inscription mode, Classical Contours or YOLO locates signs before classification. Single Glyph mode classifies your crop directly.',
          style: TextStyle(color: KemetColors.muted),
        ),
        const Divider(),
        heading('Classical computer vision'),
        const SizedBox(height: 10),
        const Text(
          'HOG + SVM uses gradients, edges and shape features to classify a sign.',
          style: TextStyle(color: KemetColors.muted),
        ),
        const Divider(),
        heading('AI Vision'),
        const SizedBox(height: 10),
        const Text(
          'Fine-tuned DINOv2 classifies each individual sign using learned visual features.',
          style: TextStyle(color: KemetColors.muted),
        ),
        const SizedBox(height: 10),
        caption('Gardiner sign identification only. No sentence translation.'),
      ],
    ),
  );
}
