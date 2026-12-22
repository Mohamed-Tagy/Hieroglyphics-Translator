import 'package:material_ui/material_ui.dart';

import '../view_model/connection_view_model.dart';

class ConnectionView extends StatefulWidget {
  const ConnectionView({super.key, required this.viewModel});

  final ConnectionViewModel viewModel;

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
  Widget build(BuildContext context) {
    final model = widget.viewModel;
    return Scaffold(
      appBar: AppBar(title: const Text('Kemet')),
      body: SafeArea(
        child: ListenableBuilder(
          listenable: model,
          builder: (context, _) {
            final status = model.status;
            return ListView(
              padding: const EdgeInsets.all(24),
              children: [
                TextField(
                  controller: _controller,
                  enabled: !model.isChecking,
                  autocorrect: false,
                  keyboardType: TextInputType.url,
                  decoration: const InputDecoration(
                    labelText: 'Server address',
                    hintText: 'http://192.168.1.10:8000',
                  ),
                  onSubmitted: model.saveAndCheck,
                ),
                const SizedBox(height: 16),
                FilledButton(
                  onPressed: model.isChecking
                      ? null
                      : () => model.saveAndCheck(_controller.text),
                  child: Text(model.isChecking ? 'Connecting…' : 'Save & test'),
                ),
                if (model.isChecking) const LinearProgressIndicator(),
                if (model.error case final error?) Text(error),
                if (status != null) ...[
                  Text('Server: ${status.health.status.name}'),
                  Text(
                    'Page recognition: ${status.health.pageReady ? 'Ready' : 'Unavailable'}',
                  ),
                  Text(
                    'Single sign: ${status.health.cropReady ? 'Ready' : 'Unavailable'}',
                  ),
                  for (final option in [
                    ...status.models.detectors,
                    ...status.models.classifiers,
                  ])
                    ListTile(
                      title: Text(option.id),
                      subtitle: Text(option.reason ?? option.device ?? ''),
                      trailing: Text(
                        option.available ? 'Ready' : 'Unavailable',
                      ),
                    ),
                ],
              ],
            );
          },
        ),
      ),
    );
  }
}
