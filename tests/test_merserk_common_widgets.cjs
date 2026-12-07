
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
let extension;
const source = fs.readFileSync(path.join(__dirname, "../web/vts_enhanced_migration.js"), "utf8")
    .replace(/^import .*;\r?\n/, "");
vm.runInNewContext(source, { app: { registerExtension(value) { extension = value; } } });
(async () => {
    for (const name of ["VTS VAE Decode Enhanced Settings", "VTS VAE Decode Tiled Colour Match",
                        "VTS Merserk Temporal Enhance", "VTS Merserk Frame Interpolate", "VTS Merserk Enhance"]) {
        function Node() { this.widgets = [{name: name.includes("VAE") ? "merserk_png_encode_workers" : "png_encode_workers", options: {max: 2048}}]; }
        await extension.beforeRegisterNodeDef(Node, {name});
        const node = new Node();
        node.onNodeCreated();
        assert.equal(node.widgets[0].options.max, Infinity);
        assert.equal(node.onConfigure, undefined);
    }
})();
