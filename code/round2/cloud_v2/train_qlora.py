from prepare_sft import ev


def validate(path, c):
    a = ev.validate_adapter(path)
    if (
        a.get("peft_type") != "LORA"
        or a.get("task_type") != "CAUSAL_LM"
        or a.get("bias") != "none"
        or a.get("lora_dropout") != c["dropout"]
        or a["r"] != c["r"]
        or a["lora_alpha"] != c["alpha"]
        or set(a["target_modules"]) != set(c["targets"])
    ):
        raise ValueError("adapter configuration mismatch")
    from safetensors import safe_open

    with safe_open(
        str(path / "adapter_model.safetensors"), framework="pt", device="cpu"
    ) as f:
        keys = list(f.keys())
        if len(keys) != 2 * 28 * len(c["targets"]) or not all(
            ".lora_A." in k or ".lora_B." in k for k in keys
        ):
            raise ValueError("non-LoRA weights or unexpected layer count")
        expected = {}
        for layer in range(28):
            for module in c["targets"]:
                area = (
                    "self_attn"
                    if module in ["q_proj", "k_proj", "v_proj", "o_proj"]
                    else "mlp"
                )
                dim_in = 6144 if module == "down_proj" else 2048
                dim_out = (
                    1024
                    if module in ["k_proj", "v_proj"]
                    else 6144
                    if module in ["up_proj", "gate_proj"]
                    else 2048
                )
                prefix = f"base_model.model.model.layers.{layer}.{area}.{module}.lora_"
                expected[prefix + "A.weight"] = [c["r"], dim_in]
                expected[prefix + "B.weight"] = [dim_out, c["r"]]
        if set(keys) != set(expected) or any(
            f.get_slice(k).get_shape() != expected[k] for k in keys
        ):
            raise ValueError("layer, module or dimensions")
        for k in keys:
            shape = f.get_slice(k).get_shape()
            if shape[0 if ".lora_A." in k else 1] != c["r"]:
                raise ValueError(k)
    return a
