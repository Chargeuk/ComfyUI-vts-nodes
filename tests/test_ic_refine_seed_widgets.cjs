const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
let extension;
const source = fs.readFileSync(path.join(__dirname, "../web/vts_ic_refine_seed.js"), "utf8")
    .replace(/^import .*;\r?\n/, "");
vm.runInNewContext(source, { app: { registerExtension(value) { extension = value; } } });

(async () => {
    let created = 0;
    function Node(widgets) { this.widgets = widgets; }
    Node.prototype.onNodeCreated = function (value) { created++; this.createdArg = value; return "native-result"; };
    await extension.beforeRegisterNodeDef(Node, {name: "VTSMiniMaxH3ICRefine"});
    const control = {name: "control_after_generate", label: "control after generate", value: "randomize", options: {serialize: false}};
    const seed = {name: "refine_seed", value: 42, linkedWidgets: [control]};
    const flag = {name: "randomize_pass_seeds", value: false, options: {}};
    const node = new Node([seed, control, flag]);
    assert.equal(node.onNodeCreated("native-arg"), "native-result");
    assert.equal(created, 1);
    assert.equal(node.createdArg, "native-arg");
    assert.equal(seed.linkedWidgets[0], control);
    assert.equal(control.options.serialize, false);
    assert.equal(flag.hidden, true);
    assert.notEqual(flag.options.serialize, false);
    // graphToPrompt invokes serializeValue for named serializable widgets even when hidden.
    const promptValue = () => flag.options.serialize === false ? undefined : flag.serializeValue(node, 2);
    for (const [mode, expected] of [["randomize", true], ["fixed", false], ["increment", false], ["decrement", false], ["randomize", true]]) {
        control.value = mode;
        assert.equal(promptValue(), expected);
    }
    node.inputs = [{name: "MODEL", link: null}, {name: "refine_seed", link: 123}];
    assert.equal(promptValue(), false); // An explicit linked seed is never randomized.
    node.inputs[1].link = null;
    node.isInputConnected = index => index === 1;
    assert.equal(promptValue(), false);
    node.isInputConnected = () => false;
    assert.equal(promptValue(), true);
    seed.linkedWidgets = [];
    assert.equal(promptValue(), true); // Unambiguous native fallback.
    node.widgets.push({name: "other_seed", value: 9});
    assert.equal(promptValue(), false); // Never borrow another seed's control.
    seed.linkedWidgets = [control];
    assert.equal(promptValue(), true); // An explicit link remains authoritative.
    seed.linkedWidgets = [];
    node.widgets = [seed, flag];
    assert.equal(promptValue(), false);
    node.widgets = [control, flag];
    assert.equal(promptValue(), false);
    const noFlag = new Node([seed, control]);
    assert.equal(noFlag.onNodeCreated("again"), "native-result");
    function Other() {}
    const original = function () { return "other"; };
    Other.prototype.onNodeCreated = original;
    await extension.beforeRegisterNodeDef(Other, {name: "VTSMiniMaxH3SplitSamplerIC"});
    assert.equal(Other.prototype.onNodeCreated, original);
})();
