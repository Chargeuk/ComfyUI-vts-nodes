const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
let extension;
const source = fs.readFileSync(path.join(__dirname, "../web/vts_enhanced_migration.js"), "utf8")
    .replace(/^import .*;\r?\n/, "");
vm.runInNewContext(source, {app: {registerExtension(value) { extension = value; }}});

(async () => {
    // Exact widget positions include ComfyUI's extra seed control widget.
    const entries = [
        ["tile_size_x",512], ["tile_size_y",512], ["overlap",64], ["temporal_size",64], ["temporal_overlap",8],
        ["return_type","DiskImage"], ["prefix","saved"], ["start_sequence",0], ["output_dir","./tmp/images"],
        ["format","png"], ["num_workers",4], ["compression_level",3], ["quality",95],
        ["fast_vae_name","None"], ["fast_vae_keep_loaded",false], ["relayvsr_seed",42],
        ["control_after_generate","fixed"], ["relayvsr_detail",0.3], ["context_source","Merserk — original frames"],
        ["context_length","5"], ["enable_merserk",true], ["merserk_direct_disk_write",false],
        ["merserk_server_url","http://192.168.1.4:7865"], ["merserk_upscaling_factor",2],
        ["merserk_nr_passes",1], ["merserk_nr_style","Default"], ["merserk_nr_intensity",1],
        ["merserk_local_tone_strength",1], ["merserk_local_structure_strength",1], ["merserk_skin_structure_strength",-1],
        ["merserk_automatic_mask",false], ["merserk_nr_color_strength",1], ["merserk_tone_preservation",0],
        ["merserk_face_skin_protection",0], ["merserk_grain_preservation",0], ["merserk_shimmer_suppression",0.7],
        ["merserk_timeout_seconds",600], ["merserk_enable_scaling",true], ["merserk_enable_neural_rendering",true],
        ["merserk_sizing_mode","Multiplier"], ["merserk_smallMaxSize",512], ["merserk_largeMaxSize",512],
        ["merserk_divisible_by",2], ["merserk_crop","disabled"], ["merserk_scale_type","small"],
        ["merserk_vsr_quality","Ultra"], ["merserk_interpolation_multiplier",2], ["merserk_webp_lossless",true],
        ["merserk_num_workers",1], ["context_return_type","DiskLatent"], ["context_output_dir","./saved/context"],
        ["context_prefix","context"], ["context_start_sequence",12], ["context_compression_level",7],
        ["latent_device_policy","Original"], ["latent_device","cpu"], ["merserk_gpu_stabilization",false], ["merserk_frame_limit",10], ["merserk_gpu_interpolation_motion",false], ["merserk_downscaling","Downscale Before Send"], ["merserk_png_encode_workers",2], ["merserk_upload_format","PNG"], ["merserk_upload_chunk_mib",0.25],
    ];
    assert.equal(entries.length, 63);
    assert.equal(entries[21][0], "merserk_direct_disk_write");
    assert.equal(entries[39][0], "merserk_sizing_mode");
    assert.equal(entries[54][0], "latent_device_policy");
    function Node() {
        this.widgets = entries.map(([name, value]) => ({name, value, options: {max: 2048}}));
        this.inputs = [];
        this.onNodeCreated();
    }
    let configured = 0, serialized = 0;
    Node.prototype.onConfigure = function () { configured++; };
    Node.prototype.onSerialize = function () { serialized++; };
    await extension.beforeRegisterNodeDef(Node, {name:"VTS VAE Decode Enhanced"});
    assert.equal(new Node().widgets[60].options.max, Infinity);
    function Settings() { this.widgets = [{name: "merserk_png_encode_workers", options: {max: 2048}}, {name: "other", options: {max: 2048}}]; this.onNodeCreated(); }
    await extension.beforeRegisterNodeDef(Settings, {name:"VTS VAE Decode Enhanced Settings"});
    assert.equal(new Settings().widgets[0].options.max, Infinity);
    assert.equal(new Settings().widgets[1].options.max, 2048);
    const current = entries.map(([, value]) => value);
    const legacy = current.filter((_, i) => i !== 21 && i !== 56 && i !== 57 && i !== 58 && i !== 59 && i !== 60 && i !== 61 && i !== 62);
    function load(values, inputs = [], properties = {}) {
        const node = new Node();
        node.inputs = inputs;
        node.widgets.forEach((w, i) => { if (i < values.length) w.value = values[i]; });
        node.onConfigure({widgets_values: values, inputs, properties});
        return node;
    }
    const valuesOf = node => node.widgets.map(w => w.value);
    for (const values of [legacy, [...legacy, "cpu"]]) {
        const node = load(values);
        assert.deepEqual(valuesOf(node), current);
        assert.equal(node.widgets[22].value, "http://192.168.1.4:7865");
        const serializedInfo = {}; node.onSerialize(serializedInfo);
        assert.equal(serializedInfo.properties.vts_enhanced_direct_schema, 1);
        const again = load(valuesOf(node), [], serializedInfo.properties);
        assert.deepEqual(valuesOf(again), current);
        const unmarked = load(valuesOf(node));
        assert.deepEqual(valuesOf(unmarked), current);
    }
    // Converted widgets retain their serialized slots; the null values and links
    // move with their actual named widgets, including the separate seed control.
    const linkedLegacy = [...legacy];
    for (const name of ["merserk_server_url", "merserk_upscaling_factor", "merserk_sizing_mode", "latent_device_policy"]) {
        linkedLegacy[entries.findIndex(entry => entry[0] === name) - 1] = null;
    }
    const inputs = ["merserk_server_url", "merserk_upscaling_factor", "merserk_sizing_mode", "latent_device_policy"]
        .map((name, i) => ({name, link: 300 + i, widget: {name}}));
    const linked = load([...linkedLegacy, "cpu"], inputs);
    assert.deepEqual(inputs.map(input => input.link), [300, 301, 302, 303]);
    for (const input of inputs) assert.equal(linked.widgets.find(w => w.name === input.name).value, null);
    assert.equal(linked.widgets[16].value, "fixed");
    assert.equal(linked.widgets[21].value, false);
    assert.equal(linked.widgets[55].value, "cpu");
    // Pre-chunk saved settings retain their upload format and gain the default.
    const preChunk = current.slice(0, -1); preChunk[61] = "Uncompressed";
    assert.deepEqual(valuesOf(load(preChunk)), [...preChunk, 0.25]);
    // Previously saved direct-output and stabilization widgets stay in place.
    assert.deepEqual(valuesOf(load(current.slice(0, -1))), current);
    assert.deepEqual(valuesOf(load(current.slice(0, -2))), current);
    assert.deepEqual(valuesOf(load(current.slice(0, -3))), current);
    const selected = [...current]; selected[59] = "Downscale After Merserk";
    assert.deepEqual(valuesOf(load(selected)), selected);
    assert.deepEqual(valuesOf(load(current.slice(0, -1), [], {vts_enhanced_direct_schema: 1})), current);
    // Correct and ambiguous layouts are never shifted or falsely marked.
    const aligned = [...current]; aligned[21] = true; aligned[54] = "CPU";
    assert.deepEqual(valuesOf(load(aligned)), aligned);
    const ambiguous = [...legacy, "unexpected padding"];
    const untouched = load(ambiguous);
    assert.deepEqual(valuesOf(untouched), [...ambiguous, false, 10, false, "Downscale Before Send", 2, "PNG", 0.25]);
    const saved = {}; untouched.onSerialize(saved);
    assert.equal(saved.properties?.vts_enhanced_direct_schema, undefined);
    // New capture controls are appended without moving old saved widgets.
    const capture = [["pre_merserk_start", 0], ["pre_merserk_end", -1], ["pre_merserk_return_type", "Tensor"],
        ["pre_merserk_prefix", "VAE_Decode_Pre_Merserk"], ["pre_merserk_start_sequence", 0],
        ["pre_merserk_output_dir", "./tmp/images"], ["pre_merserk_format", "jpg"],
        ["pre_merserk_num_workers", 16], ["pre_merserk_compression_level", 9], ["pre_merserk_quality", 95]];
    entries.push(...capture);
    const addedDefaults = capture.map(([, value]) => value);
    assert.deepEqual(valuesOf(load(legacy)), [...current, ...addedDefaults]);
    assert.deepEqual(valuesOf(load(current)), [...current, ...addedDefaults]);
    assert.deepEqual(valuesOf(load([...current, ...addedDefaults])), [...current, ...addedDefaults]);
    assert.deepEqual(valuesOf(load(preChunk)), [...preChunk, 0.25, ...addedDefaults]);
    function Standalone() {}
    const previous = function () {};
    Standalone.prototype.onConfigure = previous;
    await extension.beforeRegisterNodeDef(Standalone, {name:"VTS Merserk Temporal Enhance"});
    assert.equal(Standalone.prototype.onConfigure, previous);
    assert.ok(configured > 0 && serialized > 0);
    console.log("PASS Enhanced widget migration for short, padded, linked and current layouts");
})();
