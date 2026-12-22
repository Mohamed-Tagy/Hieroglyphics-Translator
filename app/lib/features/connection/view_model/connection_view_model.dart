import 'package:dio/dio.dart';
import 'package:flutter/foundation.dart';

import '../../../core/network/api_client.dart';
import '../../../core/network/api_config.dart';
import '../model/server_status.dart';

enum ConnectionFailure { invalidAddress, timeout, disconnected }

class ConnectionCheck {
  const ConnectionCheck({
    required this.input,
    required this.address,
    this.status,
    this.failure,
    this.error,
    this.checking = false,
  });

  final String input;
  final String? address;
  final ServerStatus? status;
  final ConnectionFailure? failure;
  final String? error;
  final bool checking;

  bool matches(String input, String? normalizedAddress) =>
      normalizedAddress == null
      ? address == null && this.input == input.trim()
      : address == normalizedAddress;
}

class ConnectionViewModel extends ChangeNotifier {
  ConnectionViewModel(this._config, this._client);

  final ApiConfig _config;
  final ApiClient _client;
  bool _disposed = false;

  bool isChecking = false;
  ConnectionCheck? _activeCheck;
  ConnectionCheck? _lastCheck;

  String get address => _config.baseUrl;
  ServerStatus? get status =>
      _activeCheck?.address == address ? _activeCheck?.status : null;
  String? get testedAddress => _lastCheck?.address;
  ServerStatus? get testedStatus => _lastCheck?.status;

  String? normalizedAddress(String input) {
    try {
      return ApiConfig.normalize(input);
    } on FormatException {
      return null;
    }
  }

  bool isActiveAddress(String input) => normalizedAddress(input) == address;

  ConnectionCheck? checkFor(String input) {
    final normalized = normalizedAddress(input);
    if (normalized == address) {
      return _activeCheck?.address == normalized ? _activeCheck : null;
    }
    final lastCheck = _lastCheck;
    return lastCheck != null && lastCheck.matches(input, normalized)
        ? lastCheck
        : null;
  }

  Future<void> saveAndCheck(String address) => _check(address, save: true);

  Future<void> testConnection(String address) => _check(address, save: false);

  void _record(ConnectionCheck check) {
    _lastCheck = check;
    if (check.address == address) _activeCheck = check;
    if (!_disposed) notifyListeners();
  }

  Future<void> _check(String input, {required bool save}) async {
    if (isChecking || _disposed) return;
    isChecking = true;
    String? normalized;
    try {
      normalized = ApiConfig.normalize(input);
      _record(
        ConnectionCheck(
          input: input.trim(),
          address: normalized,
          checking: true,
        ),
      );
      if (save) {
        await _config.save(normalized);
        // The old endpoint's readiness must never follow a newly saved URL.
        _record(
          ConnectionCheck(
            input: input.trim(),
            address: normalized,
            checking: true,
          ),
        );
      }
      final response = await _client.checkConnection(address: normalized);
      _record(
        ConnectionCheck(
          input: input.trim(),
          address: normalized,
          status: response,
        ),
      );
    } on FormatException catch (exception) {
      _record(
        ConnectionCheck(
          input: input.trim(),
          address: normalized,
          failure: ConnectionFailure.invalidAddress,
          error: exception.message,
        ),
      );
    } on DioException catch (exception) {
      final failure = switch (exception.type) {
        DioExceptionType.connectionTimeout ||
        DioExceptionType.receiveTimeout ||
        DioExceptionType.sendTimeout => ConnectionFailure.timeout,
        _ => ConnectionFailure.disconnected,
      };
      _record(
        ConnectionCheck(
          input: input.trim(),
          address: normalized,
          failure: failure,
          error: failure == ConnectionFailure.timeout
              ? 'No response. Check the address and Wi-Fi, then try again.'
              : 'Could not verify the Kemet server. Check the address and network.',
        ),
      );
    } catch (_) {
      _record(
        ConnectionCheck(
          input: input.trim(),
          address: normalized,
          failure: ConnectionFailure.disconnected,
          error: 'Could not verify the Kemet server. Check the address and network.',
        ),
      );
    } finally {
      isChecking = false;
      if (!_disposed) notifyListeners();
    }
  }

  @override
  void dispose() {
    _disposed = true;
    _client.close();
    super.dispose();
  }
}
