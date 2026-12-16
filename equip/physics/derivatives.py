"""Physical pointwise derivatives and the stationary PDE residual.

The model predicts u/u_scale and f/f_scale. Scales are fixed, training-derived,
positive quantities; no mean offsets are used. Queries are already physical
coordinates on [0,1]^2, so no hidden coordinate factors enter derivatives.
"""
import torch


def physical_predictions(prediction, scales):
    if prediction.ndim != 3 or prediction.shape[-1] != 2:
        raise ValueError("Predictions must have shape (B,Q,2)")
    scales = torch.as_tensor(scales, dtype=prediction.dtype, device=prediction.device)
    if scales.ndim == 1 and scales.shape == (2,):
        scales = scales[None].expand(prediction.shape[0], -1)
    if scales.shape != (prediction.shape[0], 2):
        raise ValueError("Physical multiplicative scales must have shape (B,2) or (2,)")
    return prediction * scales[:, None, :]


def derivatives_from_predictions(prediction, coords, scales, create_graph=True):
    """Differentiate a DDP forward result without calling around the DDP wrapper.

    coords must require gradients before forward. Query independence is required
    because summed-output differentiation is used for efficiency. The pointwise decoder
    satisfies this: only latent tokens attend to each other, never query points.
    """
    if not coords.requires_grad:
        raise ValueError("Set coords.requires_grad_(True) before model forward")
    if coords.shape != prediction.shape:
        raise ValueError("Coordinates and two-channel prediction must share (B,Q,2) shape")
    physical = physical_predictions(prediction, scales)
    u, f = physical.unbind(dim=-1)
    first = torch.autograd.grad(u.sum(), coords, create_graph=True, retain_graph=True)[0]
    ux, uy = first.unbind(dim=-1)
    uxx = torch.autograd.grad(ux.sum(), coords, create_graph=create_graph,
                              retain_graph=True)[0][..., 0]
    uyy = torch.autograd.grad(uy.sum(), coords, create_graph=create_graph,
                              retain_graph=True)[0][..., 1]
    return {"u": u, "f": f, "ux": ux, "uy": uy, "uxx": uxx, "uyy": uyy}


def derivatives(model, z, coords, coefficients, scales, create_graph=True):
    """Decode latent and return physical u,f,ux,uy,uxx,uyy at the supplied points."""
    with torch.enable_grad():
        queries = coords if coords.requires_grad else coords.detach().clone().requires_grad_(True)
        prediction = model.decode(z, queries, coefficients)
        return derivatives_from_predictions(prediction, queries, scales, create_graph)
