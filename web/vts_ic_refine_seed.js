import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "VTS.ICRefineSeedMode",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "VTSMiniMaxH3ICRefine") return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            const node = this;
            const flag = (node.widgets ?? []).find(widget => widget.name === "randomize_pass_seeds");
            if (!flag) return result;
            flag.hidden = true;
            flag.options ??= {};
            flag.options.serialize = true;
            flag.serializeValue = function () {
                const widgets = node.widgets ?? [];
                const seed = widgets.find(widget => widget.name === "refine_seed");
                if (!seed) return false;
                const inputs = node.inputs ?? [];
                const inputIndex = inputs.findIndex(input => input?.name === "refine_seed" || input?.widget?.name === "refine_seed");
                if (inputIndex >= 0 && (inputs[inputIndex].link != null || node.isInputConnected?.(inputIndex))) return false;
                const linked = (seed.linkedWidgets ?? []).filter(widget => widget?.name === "control_after_generate");
                if (linked.length === 1) return linked[0].value === "randomize";
                if (linked.length > 1) return false;
                // Only use an unlinked native control when it cannot belong to another seed.
                const seeds = widgets.filter(widget => widget.name === "seed" || widget.name?.endsWith("_seed"));
                const controls = widgets.filter(widget => widget.name === "control_after_generate");
                return seeds.length === 1 && controls.length === 1 && controls[0].value === "randomize";
            };
            return result;
        };
    },
});
