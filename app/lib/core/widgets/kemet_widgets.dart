import 'package:flutter_svg/flutter_svg.dart';
import 'package:material_ui/material_ui.dart';

import '../../features/recognition/model/recognition.dart';
import '../theme/kemet_theme.dart';

abstract final class KemetAssets {
  static const _folder = 'assets/figma/';
  static const hero = '${_folder}7c5b6b76433f914c.png';
  static const page = '${_folder}94887caae27a7f48.png';
  static const painted = '${_folder}d6cb14bad05d5720.png';
  static const glyph = '${_folder}d898293b2bb8ce5b.png';
  static const stone = '${_folder}ca81269ad35664b7.png';
  static const logo = '9c337cc8710bb309.svg';
  static const onboardingLogo = '4f550f532f6e3c8a.svg';
  static const splashLogo = '8971f23efd7aecac.svg';
}

Widget glyphIcon(String asset, {double size = 20, Color? color}) =>
    SvgPicture.asset(
      'assets/figma/$asset',
      width: size,
      height: size,
      colorFilter: color == null
          ? null
          : ColorFilter.mode(color, BlendMode.srcIn),
    );

class KemetBrand extends StatelessWidget {
  const KemetBrand({super.key, this.dark = false});
  final bool dark;

  @override
  Widget build(BuildContext context) => Row(
    mainAxisSize: MainAxisSize.min,
    children: [
      glyphIcon(KemetAssets.logo, size: 30),
      const SizedBox(width: 8),
      Text(
        'KEMET',
        style: TextStyle(
          fontWeight: FontWeight.w400,
          fontVariations: const [FontVariation('wght', 600)],
          fontSize: 15,
          letterSpacing: 3,
          color: dark ? Colors.white : KemetColors.ink,
        ),
      ),
    ],
  );
}

Widget eyebrow(String text) => Text(
  text.toUpperCase(),
  style: const TextStyle(
    fontSize: 11,
    letterSpacing: 1.45,
    height: 1.36,
    fontWeight: FontWeight.w500,
    color: KemetColors.nile,
  ),
);

Widget heading(
  String text, {
  double size = 21,
  Color color = KemetColors.ink,
}) => Text(
  text,
  style: TextStyle(
    fontFamily: 'Manrope',
    fontSize: size,
    fontWeight: FontWeight.w400,
    fontVariations: const [FontVariation('wght', 600)],
    height: 1.13,
    letterSpacing: size >= 30 ? -1.2 : -.35,
    color: color,
  ),
);

Widget caption(String text) => Text(
  text,
  style: const TextStyle(color: KemetColors.muted, fontSize: 12, height: 1.35),
);

class KemetButton extends StatelessWidget {
  const KemetButton(
    this.label, {
    super.key,
    required this.onPressed,
    this.secondary = false,
  });
  final String label;
  final VoidCallback? onPressed;
  final bool secondary;

  @override
  Widget build(BuildContext context) => SizedBox(
    height: 56,
    width: double.infinity,
    child: FilledButton(
      onPressed: onPressed,
      style: FilledButton.styleFrom(
        backgroundColor: secondary ? KemetColors.warm : KemetColors.ink,
        foregroundColor: secondary ? KemetColors.ink : Colors.white,
        disabledBackgroundColor: KemetColors.control,
        disabledForegroundColor: KemetColors.muted,
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16),
          side: secondary
              ? const BorderSide(color: KemetColors.border)
              : BorderSide.none,
        ),
        textStyle: const TextStyle(
          fontFamily: 'Inter',
          fontSize: 15,
          fontWeight: FontWeight.w400,
          fontVariations: [FontVariation('wght', 600)],
        ),
      ),
      child: Text(label, textAlign: TextAlign.center),
    ),
  );
}

class ModeControl extends StatelessWidget {
  const ModeControl({super.key, required this.mode, required this.onChanged});
  final RecognitionMode mode;
  final ValueChanged<RecognitionMode> onChanged;

  @override
  Widget build(BuildContext context) => Container(
    height: 54,
    padding: const EdgeInsets.all(5),
    decoration: BoxDecoration(
      color: KemetColors.control,
      borderRadius: BorderRadius.circular(16),
    ),
    child: Row(
      children: [
        for (final item in RecognitionMode.values)
          Expanded(
            child: InkWell(
              borderRadius: BorderRadius.circular(12),
              onTap: () => onChanged(item),
              child: Container(
                alignment: Alignment.center,
                decoration: BoxDecoration(
                  color: item == mode ? Colors.white : Colors.transparent,
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Text(
                  item.label,
                  textAlign: TextAlign.center,
                  style: TextStyle(
                    fontSize: 12,
                    color: item == mode ? KemetColors.ink : KemetColors.muted,
                  ),
                ),
              ),
            ),
          ),
      ],
    ),
  );
}

class ConnectionPill extends StatelessWidget {
  const ConnectionPill({
    super.key,
    required this.connected,
    required this.checking,
    this.degraded = false,
    this.label,
  });
  final bool connected, checking, degraded;
  final String? label;

  @override
  Widget build(BuildContext context) => Container(
    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 7),
    decoration: BoxDecoration(
      color: KemetColors.control,
      borderRadius: BorderRadius.circular(24),
    ),
    child: Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          width: 7,
          height: 7,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: checking || degraded
                ? KemetColors.gold
                : connected
                ? KemetColors.green
                : KemetColors.red,
          ),
        ),
        const SizedBox(width: 6),
        Text(
          label ??
              (checking
                  ? 'Connecting'
                  : degraded
                  ? 'Limited'
                  : connected
                  ? 'Connected'
                  : 'Disconnected'),
          style: const TextStyle(fontSize: 12),
        ),
      ],
    ),
  );
}

class KemetPhoto extends StatelessWidget {
  const KemetPhoto({
    super.key,
    required this.asset,
    this.height = 210,
    this.radius = 24,
    this.child,
  });
  final String asset;
  final double height, radius;
  final Widget? child;

  @override
  Widget build(BuildContext context) => ClipRRect(
    borderRadius: BorderRadius.circular(radius),
    child: SizedBox(
      height: height,
      width: double.infinity,
      child: Stack(
        fit: StackFit.expand,
        children: [
          Image.asset(asset, fit: BoxFit.cover),
          ?child,
        ],
      ),
    ),
  );
}

double screenBottomPadding(BuildContext context) =>
    (24.0 - MediaQuery.paddingOf(context).bottom).clamp(0.0, 24.0);

class ScreenBody extends StatelessWidget {
  const ScreenBody({super.key, required this.children, this.actions});
  final List<Widget> children;
  final List<Widget>? actions;

  @override
  Widget build(BuildContext context) => SafeArea(
    top: false,
    child: Padding(
      padding: EdgeInsets.fromLTRB(24, 8, 24, screenBottomPadding(context)),
      child: Column(
        children: [
          Expanded(child: ListView(children: children)),
          if (actions != null) ...[
            const SizedBox(height: 8),
            for (final action in actions!)
              Padding(padding: const EdgeInsets.only(top: 8), child: action),
          ],
        ],
      ),
    ),
  );
}
