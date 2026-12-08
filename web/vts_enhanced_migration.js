import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "VTS.EnhancedDirectOutputMigration",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!["VTS VAE Decode Enhanced", "VTS VAE Decode Enhanced Settings",
              "VTS VAE Decode Tiled Colour Match", "VTS Merserk Temporal Enhance",
              "VTS Merserk Frame Interpolate", "VTS Merserk Enhance"].includes(nodeData.name)) return;
        // ComfyUI supplies an implicit INT maximum; this one control is unbounded.
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            const widget = (this.widgets ?? []).find(item => ["merserk_png_encode_workers", "png_encode_workers"].includes(item.name));
            if (widget?.options) widget.options.max = Infinity;
            return result;
        };
        if (nodeData.name !== "VTS VAE Decode Enhanced") return;
        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onCreated?.apply(this, arguments);
            this.vtsEnhancedDirectSchemaKnown = true;
            this.vtsEnhancedDefaults = new Map((this.widgets ?? []).map(widget => [widget.name, widget.value]));
            return result;
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const result = onConfigure?.apply(this, arguments);
            if (info.properties?.vts_enhanced_direct_schema) {
                this.vtsEnhancedDirectSchemaKnown = true;
                return result;
            }
            this.vtsEnhancedDirectSchemaKnown = false;
            if (!Array.isArray(info.widgets_values)) return result;
            const widgets = this.widgets ?? [];
            const values = info.widgets_values;
            const index = name => widgets.findIndex(widget => widget.name === name);
            const direct = index("merserk_direct_disk_write");
            const server = index("merserk_server_url");
            const factor = index("merserk_upscaling_factor");
            const sizing = index("merserk_sizing_mode");
            const policy = index("latent_device_policy");
            const device = index("latent_device");
            const stabilization = index("merserk_gpu_stabilization");
            // Trailing controls do not belong to the older direct-output migration.
            const limit = index("merserk_frame_limit");
            const motion = index("merserk_gpu_interpolation_motion");
            const downscaling = index("merserk_downscaling");
            const workers = index("merserk_png_encode_workers");
            const uploadFormat = index("merserk_upload_format");
            const chunk = index("merserk_upload_chunk_mib");
            const preMerserk = index("pre_merserk_start");
            const baselineEnd = preMerserk >= 0 ? preMerserk : widgets.length;
            const beforeChunk = chunk === baselineEnd - 1 ? chunk : baselineEnd;
            const beforeUpload = uploadFormat === beforeChunk - 1 ? uploadFormat : beforeChunk;
            const beforeWorkers = workers === beforeUpload - 1 ? workers : beforeUpload;
            const suffixLength = downscaling === beforeWorkers - 1 ? downscaling : beforeWorkers;
            const beforeMotion = motion === suffixLength - 1 ? motion : suffixLength;
            const suffixEnd = limit === beforeMotion - 1 ? limit : beforeMotion;
            const oldWidgetCount = stabilization === suffixEnd - 1 ? stabilization : suffixEnd;
            if (direct < 0 || server !== direct + 1 || factor !== direct + 2 || sizing < factor
                    || policy <= sizing || device !== policy + 1 || device !== oldWidgetCount - 1
                    || (values.length !== oldWidgetCount - 1 && values.length !== oldWidgetCount
                        && values.length !== suffixEnd && values.length !== beforeMotion && values.length !== suffixLength
                        && values.length !== beforeWorkers && values.length !== beforeUpload && values.length !== beforeChunk
                        && values.length !== baselineEnd && values.length !== widgets.length)) return result;
            const linked = name => (info.inputs ?? []).some(input =>
                (input.name === name || input.widget?.name === name) && input.link != null);
            if (typeof values[direct] === "boolean"
                    || values[direct] == null && linked("merserk_direct_disk_write")
                       && typeof values[server] === "string") {
                this.vtsEnhancedDirectSchemaKnown = true;
                return result;
            }
            if (values.length > oldWidgetCount) return result;
            const old = name => values[index(name) - 1];
            const oldServer = values[direct];
            const isServer = typeof oldServer === "string" && oldServer.length > 0
                || oldServer == null && linked("merserk_server_url");
            const oldFactor = old("merserk_upscaling_factor");
            const isFactor = typeof oldFactor === "number" && Number.isFinite(oldFactor)
                || oldFactor == null && linked("merserk_upscaling_factor");
            const oldSizing = old("merserk_sizing_mode");
            const isSizing = ["Scale to Min", "Multiplier"].includes(oldSizing)
                || oldSizing == null && linked("merserk_sizing_mode");
            const oldPolicy = old("latent_device_policy");
            const isPolicy = ["Original", "CPU", "Specified"].includes(oldPolicy)
                || oldPolicy == null && linked("latent_device_policy");
            const oldDevice = old("latent_device");
            const isDevice = typeof oldDevice === "string" && oldDevice.length > 0
                || oldDevice == null && linked("latent_device");
            // A full-length old array can have one UI-padded final widget. Only
            // discard it when it matches the old device or the new default.
            const padded = values.length === oldWidgetCount;
            const padding = values[values.length - 1];
            const validPadding = !padded || padding === oldDevice
                || padding === this.vtsEnhancedDefaults?.get("latent_device");
            if (!isServer || !isFactor || !isSizing || !isPolicy || !isDevice || !validPadding) return result;
            // LiteGraph has already applied positional values. Restore the old
            // suffix by the live widget order, including seed control widgets;
            // linked inputs and their link IDs are left untouched.
            this.vtsEnhancedDirectSchemaKnown = true;
            widgets[direct].value = false;
            for (let i = direct + 1; i < oldWidgetCount; i++) widgets[i].value = values[i - 1];
            return result;
        };
        const onSerialize = nodeType.prototype.onSerialize;
        nodeType.prototype.onSerialize = function (info) {
            const result = onSerialize?.apply(this, arguments);
            if (this.vtsEnhancedDirectSchemaKnown) (info.properties ??= {}).vts_enhanced_direct_schema = 1;
            return result;
        };
    },
});
