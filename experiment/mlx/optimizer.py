"""MLX AdamW optimizer with per-parameter-group learning rates."""

import mlx.core as mx
from mlx.utils import tree_flatten


class AdamW:
    """Per-parameter-group AdamW optimizer for MLX."""

    def __init__(self, model, unembedding_lr, embedding_lr, matrix_lr,
                 weight_decay, adam_betas, scalar_lr):
        self.beta1, self.beta2 = adam_betas
        self.eps = 1e-10
        self.step_count = 0
        self.lr_multiplier = 1.0

        # Build param groups with per-parameter learning rates
        self.groups = []
        self._first_moments = {}
        self._second_moments = {}

        # Categorize parameters
        params = dict(tree_flatten(model.parameters()))
        for path, param in params.items():
            if "lm_head" in path:
                lr = unembedding_lr
            elif "wte" in path or "value_embeds" in path:
                lr = embedding_lr
            elif "resid_lambdas" in path:
                lr = scalar_lr * 0.01
            elif "x0_lambdas" in path:
                lr = scalar_lr
            else:
                lr = matrix_lr

            # Scale LR proportional to 1/sqrt(dmodel/768)
            n_embd = model.config.n_embd
            dmodel_lr_scale = (n_embd / 768) ** -0.5

            self.groups.append({
                "path": path,
                "param": param,
                "base_lr": lr * dmodel_lr_scale,
                "weight_decay": weight_decay if "wte" not in path and "value_embeds" not in path and "lm_head" not in path and "lambdas" not in path else 0.0,
            })
            self._first_moments[path] = mx.zeros_like(param)
            self._second_moments[path] = mx.zeros_like(param)

    def _set_path_value(self, model, path, value):
        """Set a nested model parameter by its dot-separated path."""
        parts = path.split(".")
        obj = model
        for part in parts[:-1]:
            if isinstance(obj, dict):
                obj = obj[part]
            elif isinstance(obj, list):
                obj = obj[int(part)]
            else:
                obj = getattr(obj, part)
        last = parts[-1]
        if isinstance(obj, dict):
            obj[last] = value
        elif isinstance(obj, list):
            obj[int(last)] = value
        else:
            setattr(obj, last, value)

    def set_lr_multiplier(self, multiplier):
        self.lr_multiplier = multiplier

    def update(self, model, grads):
        self.step_count += 1
        flat_grads = dict(tree_flatten(grads))

        for group in self.groups:
            path = group["path"]
            if path not in flat_grads:
                continue
            grad = flat_grads[path]
            param = group["param"]

            # Cast to float32 for update
            p = param.astype(mx.float32)
            g = grad.astype(mx.float32)
            m = self._first_moments[path]
            v = self._second_moments[path]

            lr = group["base_lr"] * self.lr_multiplier
            wd = group["weight_decay"]

            # Weight decay
            if wd > 0:
                p = p * (1 - lr * wd)

            # Adam update
            m = self.beta1 * m + (1 - self.beta1) * g
            v = self.beta2 * v + (1 - self.beta2) * (g * g)

            bias1 = 1 - self.beta1 ** self.step_count
            bias2 = 1 - self.beta2 ** self.step_count
            m_hat = m / bias1
            v_hat = v / bias2

            p = p - lr * m_hat / (mx.sqrt(v_hat) + self.eps)

            # Store back
            self._first_moments[path] = m
            self._second_moments[path] = v

            # Cast back to original dtype
            new_param = p.astype(param.dtype)
            group["param"] = new_param
            self._set_path_value(model, path, new_param)

    @property
    def state(self):
        """Return all optimizer state arrays for mx.eval()."""
        return list(self._first_moments.values()) + list(self._second_moments.values())
