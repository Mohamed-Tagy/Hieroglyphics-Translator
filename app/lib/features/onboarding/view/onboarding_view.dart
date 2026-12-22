import 'dart:async';

import 'package:material_ui/material_ui.dart';

import '../../../core/theme/kemet_theme.dart';
import '../../../core/widgets/kemet_widgets.dart';

class OnboardingView extends StatefulWidget {
  const OnboardingView({super.key, required this.onComplete});
  final VoidCallback onComplete;

  @override
  State<OnboardingView> createState() => _OnboardingViewState();
}

class _OnboardingViewState extends State<OnboardingView> {
  int page = -1;
  Timer? _timer;
  static const _titles = [
    'Discover the language\nof ancient Egypt.',
    'Point your camera.\nReveal the signs.',
    'Every sign has\na story.',
  ];
  static const _images = [
    KemetAssets.hero,
    KemetAssets.page,
    KemetAssets.glyph,
  ];
  static const _captions = [
    'Stela of Ptahmose · The Met',
    'Relief fragment · The Met',
    'Owl sign · Relief detail',
  ];
  static const _indices = [
    '01  /  Discovery',
    '02  /  Recognition',
    '03  /  Exploration',
  ];
  static const _descriptions = [
    'Explore the signs carved into monuments, temples and ancient artifacts.',
    'Capture an inscription or choose a photo to detect individual hieroglyphs.',
    'Identify Gardiner codes and explore verified information about the signs you discover.',
  ];

  @override
  void initState() {
    super.initState();
    _timer = Timer(const Duration(milliseconds: 1100), () {
      if (mounted) setState(() => page = 0);
    });
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (page < 0) {
      return Scaffold(
        backgroundColor: KemetColors.camera,
        body: Stack(
          fit: StackFit.expand,
          children: [
            Opacity(
              opacity: .14,
              child: Image.asset(KemetAssets.hero, fit: BoxFit.cover),
            ),
            Center(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  glyphIcon(KemetAssets.splashLogo, size: 96),
                  const SizedBox(height: 26),
                  const Text(
                    'K E M E T',
                    style: TextStyle(color: Colors.white, fontSize: 36),
                  ),
                  const SizedBox(height: 8),
                  const Text(
                    'Ancient symbols. Modern vision.',
                    style: TextStyle(color: Color(0xFFE2CDA9)),
                  ),
                ],
              ),
            ),
            const Align(
              alignment: Alignment(0, .93),
              child: Text(
                'A FIELD GUIDE TO EGYPTIAN SIGNS',
                style: TextStyle(
                  color: Colors.white70,
                  fontSize: 11,
                  letterSpacing: 1.4,
                ),
              ),
            ),
          ],
        ),
      );
    }
    return Scaffold(
      appBar: AppBar(
        leading: page == 0
            ? null
            : IconButton(
                icon: glyphIcon('b47c2447388bf2c0.svg'),
                onPressed: () => setState(() => page--),
              ),
        automaticallyImplyLeading: false,
        title: const KemetBrand(),
        centerTitle: false,
        actions: [
          TextButton(onPressed: widget.onComplete, child: const Text('Skip')),
        ],
      ),
      body: ScreenBody(
        actions: [
          Row(
            children: List.generate(
              3,
              (i) => AnimatedContainer(
                duration: const Duration(milliseconds: 150),
                margin: const EdgeInsets.only(right: 5),
                width: page == i ? 24 : 8,
                height: 5,
                decoration: BoxDecoration(
                  color: page == i ? KemetColors.nile : KemetColors.border,
                  borderRadius: BorderRadius.circular(4),
                ),
              ),
            ),
          ),
          KemetButton(
            page == 2 ? 'Start Exploring' : 'Continue',
            onPressed: page == 2
                ? widget.onComplete
                : () => setState(() => page++),
          ),
        ],
        children: [
          KemetPhoto(
            asset: _images[page],
            height: 324,
            child: page == 2
                ? const Align(
                    alignment: Alignment(-.85, .82),
                    child: Chip(label: Text('G17  /  Gardiner code')),
                  )
                : null,
          ),
          const SizedBox(height: 12),
          caption(_captions[page]),
          const SizedBox(height: 30),
          eyebrow(_indices[page]),
          const SizedBox(height: 8),
          heading(_titles[page], size: 34),
          const SizedBox(height: 8),
          Text(
            _descriptions[page],
            style: const TextStyle(fontSize: 15, color: KemetColors.muted),
          ),
        ],
      ),
    );
  }
}
