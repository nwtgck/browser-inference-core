// Startup-only selector belonging to the existing GPU-profile artifact.
addToLibrary({
  $LcbWebGpuProductionMode: 0,
  $LcbWebGpuProductionMode__postset: "LcbWebGpuProductionMode = Module['bicoreWebGpuProfileMode'] === 'production' ? 1 : 0; Module['bicoreWebGpuProductionProfilingVersion'] = 1;",

  lcb_webgpu_profile_production_mode__deps: ['$LcbWebGpuProductionMode'],
  lcb_webgpu_profile_production_mode__sig: 'i',
  lcb_webgpu_profile_production_mode: () => LcbWebGpuProductionMode,
});
