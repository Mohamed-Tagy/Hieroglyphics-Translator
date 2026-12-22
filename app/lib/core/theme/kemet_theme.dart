import 'package:material_ui/material_ui.dart';

abstract final class KemetColors {
  static const background = Color(0xFFF8F7F4);
  static const ink = Color(0xFF1C2326);
  static const muted = Color(0xFF626B6D);
  static const nile = Color(0xFF285C59);
  static const gold = Color(0xFFB58C50);
  static const warm = Color(0xFFF5F2EB);
  static const border = Color(0xFFE8E5DF);
  static const control = Color(0xFFF0EEE9);
  static const camera = Color(0xFF101415);
  static const green = Color(0xFF328165);
  static const red = Color(0xFFB7443E);
}

ThemeData kemetTheme() => ThemeData(
  colorScheme: ColorScheme.fromSeed(seedColor: KemetColors.nile).copyWith(
    primary: KemetColors.nile,
    surface: Colors.white,
    onSurface: KemetColors.ink,
  ),
  fontFamily: 'Inter',
  scaffoldBackgroundColor: KemetColors.background,
  appBarTheme: const AppBarTheme(
    backgroundColor: KemetColors.background,
    foregroundColor: KemetColors.ink,
    elevation: 0,
    centerTitle: true,
    titleTextStyle: TextStyle(
      color: KemetColors.ink,
      fontFamily: 'Manrope',
      fontWeight: FontWeight.w400,
      fontVariations: [FontVariation('wght', 600)],
      fontSize: 17,
    ),
  ),
  textTheme: const TextTheme(
    bodyMedium: TextStyle(fontSize: 14, height: 1.45, color: KemetColors.ink),
    bodySmall: TextStyle(fontSize: 12, height: 1.35, color: KemetColors.muted),
  ),
  dividerColor: KemetColors.border,
  inputDecorationTheme: InputDecorationTheme(
    filled: true,
    fillColor: Colors.white,
    contentPadding: const EdgeInsets.symmetric(horizontal: 14, vertical: 14),
    border: OutlineInputBorder(
      borderRadius: BorderRadius.circular(16),
      borderSide: const BorderSide(color: KemetColors.border),
    ),
    enabledBorder: OutlineInputBorder(
      borderRadius: BorderRadius.circular(16),
      borderSide: const BorderSide(color: KemetColors.border),
    ),
  ),
);
