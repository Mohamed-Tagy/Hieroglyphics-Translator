import 'package:dio/dio.dart';

import '../../features/connection/model/server_status.dart';
import 'api_config.dart';

class ApiClient {
  ApiClient(this._config) {
    _dio.interceptors.add(
      InterceptorsWrapper(
        onRequest: (options, handler) {
          options.baseUrl = _config.baseUrl;
          handler.next(options);
        },
      ),
    );
  }

  final ApiConfig _config;
  final Dio _dio = Dio(
    BaseOptions(
      connectTimeout: const Duration(seconds: 6),
      receiveTimeout: const Duration(seconds: 6),
    ),
  );

  Future<ServerStatus> checkConnection() async {
    final healthResponse = await _dio.get<Map<String, dynamic>>(
      '/health',
      options: Options(validateStatus: (code) => code == 200 || code == 503),
    );
    final health = ServerHealth.fromJson(healthResponse.data!);
    final modelsResponse = await _dio.get<Map<String, dynamic>>('/models');
    return ServerStatus(health, ModelCatalog.fromJson(modelsResponse.data!));
  }

  void close() => _dio.close(force: true);
}
