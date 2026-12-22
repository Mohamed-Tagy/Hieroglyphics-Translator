enum HealthStatus { ready, degraded, unavailable }

class ServerHealth {
  const ServerHealth({
    required this.status,
    required this.cropReady,
    required this.pageReady,
  });

  final HealthStatus status;
  final bool cropReady;
  final bool pageReady;

  factory ServerHealth.fromJson(Map<String, dynamic> json) => ServerHealth(
    status: HealthStatus.values.byName(json['status'] as String),
    cropReady: json['crop_ready'] as bool,
    pageReady: json['page_ready'] as bool,
  );
}

class ModelOption {
  const ModelOption({
    required this.id,
    required this.available,
    required this.reason,
    required this.device,
    required this.top5Available,
    required this.defaultThreshold,
  });

  final String id;
  final bool available;
  final String? reason;
  final String? device;
  final bool top5Available;
  final double? defaultThreshold;

  factory ModelOption.fromJson(Map<String, dynamic> json) => ModelOption(
    id: json['id'] as String,
    available: json['available'] as bool,
    reason: json['reason'] as String?,
    device: json['device'] as String?,
    top5Available: json['top5_available'] as bool,
    defaultThreshold: (json['default_threshold'] as num?)?.toDouble(),
  );
}

class ModelCatalog {
  const ModelCatalog({
    required this.classifiers,
    required this.detectors,
    required this.glossaryAvailable,
  });

  final List<ModelOption> classifiers;
  final List<ModelOption> detectors;
  final bool glossaryAvailable;

  factory ModelCatalog.fromJson(Map<String, dynamic> json) {
    List<ModelOption> parse(String key) => (json[key] as List)
        .map((item) => ModelOption.fromJson(item as Map<String, dynamic>))
        .toList(growable: false);

    return ModelCatalog(
      classifiers: parse('classifiers'),
      detectors: parse('detectors'),
      glossaryAvailable: json['glossary_available'] as bool,
    );
  }
}

class ServerStatus {
  const ServerStatus(this.health, this.models);

  final ServerHealth health;
  final ModelCatalog models;
}
