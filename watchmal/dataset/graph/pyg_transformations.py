
import numpy as np
import torch

import omegaconf
from omegaconf import OmegaConf

# watchmal imports
from watchmal.dataset.graph.data_utils import match_type
from watchmal.utils.logging_utils_caverns import setup_logging

log = setup_logging(__name__)


"""
This file should contain all the callables (i.e python functions or class with a __call__ attribut) 
used for creating graph datasets.

"""
class Normalize(torch.nn.Module):
    """Normalize a torch_geometric Data object with mean and standard deviation.
    Given mean: ``(mean[1],...,mean[n])`` and std: ``(std[1],..,std[n])`` for ``n``
    channels, this transform will normalize each channel of the input
    ``torch.*Tensor`` i.e.,
    ``output[channel] = (input[channel] - mean[channel]) / std[channel]``

    .. note::
        This transform acts out of place, i.e., it does not mutate the input tensor.

    Args:
        mean (sequence): Sequence of means for each channel.
        std (sequence): Sequence of standard deviations for each channel.
        inplace(bool,optional): Bool to make this operation in-place.

    """

    def __init__(
            self, 
            feat_norm,
            target_norm=None, 
            apply_log=[False],
            target_apply_log=[False],
            eps=1e-8, 
            inplace=False        
    ):
        
        super().__init__()
        
        self.feat_norm   = feat_norm
        self.target_norm = target_norm
        self.eps         = eps
        self.inplace     = inplace
        self.apply_log   = apply_log
        self.target_apply_log = target_apply_log

        # For hydra compatibility
        if isinstance(self.feat_norm, omegaconf.listconfig.ListConfig):
            self.feat_norm = OmegaConf.to_container(self.feat_norm)
            if self.target_norm is not None:
                self.target_norm = OmegaConf.to_container(self.target_norm)

        # Need to convert list to torch tensor to perform addition & subtraction
        self.feat_norm = torch.tensor(self.feat_norm)
        if self.target_norm is not None:
            self.target_norm = torch.tensor(self.target_norm)


    def forward(self, data):
        """
        self.feat_norm and self.target_norm must contain Tensor object
        """    
   
        if self.feat_norm is not None:

            if data.x.dim() == 1:
                data.x = torch.unsqueeze_copy(data.x, 1)
                # print(f"Data size after unsqueeze {data.x.dim()} ; {data.x.size()}")

            for ft_index in range(data.x.size(dim=1)):
                if self.apply_log[ft_index]:
                    ##log1p to handle zero charge
                    data.x[:, ft_index] = (data.x[:, ft_index].log1p() - self.feat_norm[1, ft_index].log1p()) / (self.feat_norm[0, ft_index].log1p() - self.feat_norm[1, ft_index].log1p() + self.eps) 
                else :
                    data.x[:, ft_index] = (data.x[:, ft_index] - self.feat_norm[1, ft_index]) / (self.feat_norm[0, ft_index] - self.feat_norm[1, ft_index] + self.eps)

        if self.target_norm is not None:
            data.y = torch.squeeze(data.y) # Remove any 1d dimension of the tensor for compatibility with the way we compute normalization            
            
            # Erwan - To do : add support for multi dim target with log norm
            if self.target_apply_log[0]:
                # log1p, as for the features above.
                data.y = (torch.log1p(data.y) - torch.log1p(self.target_norm[1])) / (torch.log1p(self.target_norm[0]) - torch.log1p(self.target_norm[1]) + self.eps)
            else :
                data.y = (data.y - self.target_norm[1]) / (self.target_norm[0] - self.target_norm[1] + self.eps)

        return data


class MapLabels(torch.nn.Module):
    """
    Arguments:
        label_set (list of integers) : which label to assign the PID to.
            For example label_set=[11, 13, 111] will convert 11 -> 0, 13 -> 1 and 111 -> 2.
        label_col (int, optional) : column of data.y holding the label. When given, only
            that column is remapped and the other columns (e.g. regression targets) are
            kept; when None, data.y is the label and is replaced by the mapped index.
    """
    def __init__(self, label_set: list, label_col: int | None = None):
        super().__init__()
        self.label_set = list(label_set)
        self.label_col = label_col

    def forward(self, data):
        if self.label_col is None:
            new_target = self.label_set.index(data.y)
            data.y = torch.tensor([new_target])
            return data

        y = data.y.clone()
        y[..., self.label_col] = self.label_set.index(int(y[..., self.label_col].item()))
        data.y = y
        return data


class AddFeaturesInData(torch.nn.Module):
    def __init__(
        self,
        feature_names: list[str],
        min_vals: list[float],
        max_vals: list[float],
        charge_index: int | None = None,
        eps: float = 1e-10,
    ):
        super().__init__()
        assert (
            'event_total_charge' not in feature_names or charge_index is not None
        ), "If you normalize event_total_charge you must pass a charge_index"

        self.feature_names = feature_names
        self.charge_index = charge_index

        # register buffers so that .to(device) moves them automatically

        min_vals = OmegaConf.to_container(min_vals, resolve=True)
        max_vals = OmegaConf.to_container(max_vals, resolve=True)
        #print(f"Min values: {min_vals}")
        #print(f"Max values: {max_vals}")

        self.register_buffer('min_vals', torch.tensor(min_vals, dtype=torch.float))
        self.register_buffer('max_vals', torch.tensor(max_vals, dtype=torch.float))
        
        # precompute denominator = max – min + eps
        self.register_buffer('denom_vals',
                             self.max_vals - self.min_vals + eps)

    def forward(self, data):

        if data.x.dim() == 1:
            data.x = data.x.unsqueeze(1)
        
        # grab x-device once
        device = data.x.device


        for i, name in enumerate(self.feature_names):

            lo   = self.min_vals[i]   # already on `device`
            rng  = self.denom_vals[i] # ditto
            #print(f"Adding feature {name} with lo: {lo}, rng: {rng})")

            if name == 'n_hits':
                # We suppose number of nodes is data.x.shape[0]
                count = torch.tensor(data.x.size(0), device=device, dtype=torch.float)
                value = (count - lo) / rng

            elif name == 'event_total_charge':
                charge = data.x[:, self.charge_index].sum()
                value  = (charge - lo) / rng

            elif name == 'prefit':
                prefit = data.prefit if hasattr(data, 'prefit') else None
                prefit_dim = prefit.size(dim=0) if prefit is not None else 0
                if prefit is not None:
                    value = (prefit - self.min_vals[i:prefit_dim+1]) / self.denom_vals[i:prefit_dim+1]
                else:
                    log.warning("Data does not have 'prefit' attribute. Skipping feature addition.")
                    value = None
                
            else:
                raise ValueError(f"Unknown feature {name!r}")

            setattr(data, name, value)

        return data


class AddFeaturesToNodes(AddFeaturesInData):
    """AddFeaturesInData's per-event features (n_hits, event_total_charge), normalised the same way, as extra
    input columns on every hit instead of event attributes, so the event's scale reaches the model through each
    node's features. Inserted into data.x at ``insert_at``, before the PMT positions (RandomCylindricalTransform
    reads the last three columns as positions). Runs before Normalize, which needs an entry per inserted column
    (max 1, min 0, no log: they are already normalised)."""

    def __init__(self, *args, insert_at=2, **kwargs):
        super().__init__(*args, **kwargs)
        assert set(self.feature_names) <= {'n_hits', 'event_total_charge'}, \
            "AddFeaturesToNodes takes the scalar per-event features only"
        self.insert_at = insert_at

    def forward(self, data):
        data = super().forward(data)
        n = data.x.size(0)
        cols = torch.stack([getattr(data, name).reshape(()).expand(n).to(data.x.dtype)
                            for name in self.feature_names], dim=1)
        for name in self.feature_names:
            del data[name]
        data.x = torch.cat([data.x[:, :self.insert_at], cols, data.x[:, self.insert_at:]], dim=1)
        return data


class FiTQunPrimaryHits(torch.nn.Module):
    """Keeps the hits fiTQun's sub-eventing gives its primary fit, from a file written by
    RootToH5Graph's make_subevents.py (one row per event of the dataset's h5, read at data.idx):
    each PMT's earliest hit in the primary window [start, end), minus the hits within
    [-30, +60] ns residual of an in-gate sub-event (fiTQun::MaskIngates), the residual taken from
    the window's prefit vertex. Runs first, on the raw hit times (column ``time_col`` of data.x)
    and positions (data.pos), before any transform shifts or rotates them."""

    C0 = 29.9792458  # cm/ns

    def __init__(self, subevent_path, time_col=0, n_water=1.38, res=(30., 60.)):
        super().__init__()
        import h5py
        with h5py.File(subevent_path, "r") as f:  # small: read whole, shared by forked workers
            self.window = f["window"][:]
            self.vertex = f["vertex"][:]
            self.ingate_peaks = f["ingate_peaks"][:]
        self.time_col = time_col
        self.inv_cwt = n_water / self.C0
        self.res = tuple(res)

    def forward(self, data):
        i = data.idx
        t = data.x[:, self.time_col].double()
        pos = data.pos.double()
        w0, w1 = (float(v) for v in self.window[i])
        if not np.isfinite(w0):
            raise ValueError(f"No sub-event window for event {i}: was make_subevents.py run over it?")

        in_win = torch.nonzero((t >= w0) & (t < w1)).squeeze(1)
        # fQEventManager::SetGate: one hit per PMT, its earliest (hits of a PMT share a position)
        _, pmt = torch.unique(pos[in_win], dim=0, return_inverse=True)
        order = torch.argsort(pmt * (w1 - w0 + 1.) + (t[in_win] - w0), stable=True)
        first = torch.ones(order.numel(), dtype=torch.bool)
        first[1:] = pmt[order[1:]] != pmt[order[:-1]]
        keep = torch.zeros(t.numel(), dtype=torch.bool)
        keep[in_win[order[first]]] = True

        peaks = self.ingate_peaks[i]
        peaks = peaks[np.isfinite(peaks)]
        if peaks.size:
            vtx = torch.as_tensor(self.vertex[i, :3], dtype=torch.float64)
            tof_corr = t - torch.linalg.norm(pos - vtx, dim=1) * self.inv_cwt
            for tp in peaks:
                r = tof_corr - float(tp)
                keep &= ~((r >= -self.res[0]) & (r <= self.res[1]))

        data.x = data.x[keep]
        data.pos = data.pos[keep]
        return data


class ConvertAndToDict(torch.nn.Module):
    """
    Arguments:
        feature_to_type (string)      : type to convert each feature to
        target_to_type (string)       : type to convert the target to 

    Note :
        - "idx" is only used when looking at the output folder (for evaluation only in watchmal)
        - The class Negative Log Likelyhood of torch requires int as labels
    """

    def __init__(self, feature_to_type: str, target_to_type: str):
        super().__init__()

        # We consider homogeneous graphs for now (the 'Data' obj). 
        # So all features are of the same type
        # Hence the should be converted to the same type also (no need to make a list for feat..type and target..type)
        self.feature_to_type = match_type(feature_to_type) 
        self.target_to_type  = match_type(target_to_type)

    def forward(self, data):

        # log.info(f"\n\nType de data : {type(data.y)}")
        # log.info(f"Convert - Contenant : {data.y}\n\n")
        
        if isinstance(data, dict): 
            return data

        data.x = data.x.to(self.feature_to_type)
        data.y = data.y.to(self.target_to_type)

        data_dict = {
            'data': data,
            'target': data.y,
            'indice': data.idx # might a better for for this. We duplicate the idx information (data + dict)
        }

        return data_dict 
    


class Threshold(torch.nn.Module):

    def __init__(self, key: str, max_thresholds: list, min_thresholds: list):

        super().__init__()

        self.key = key

        # And inf when no thresholds
        max_thresholds = [value if value is not None else torch.inf for value in max_thresholds]
        min_thresholds = [value if value is not None else -torch.inf for value in min_thresholds]

        # Convert to torch tensor necessary for torch.maximum and torch.minimum
        self.max_thresholds = torch.tensor(max_thresholds)
        self.min_thresholds = torch.tensor(min_thresholds)

        assert len(self.max_thresholds) == len(self.min_thresholds), f"max_threshold and min_thresold should be of same lentgh. Received {len(self.max_thresholds)} and {len(self.min_thresholds)}."

    def forward(self, data):

        #log.info(f"\n\nType de data : {type(data)}")
        #log.info(f"Threshold - Contenant : {data.x[:5]}\n\n")

        att = getattr(data, self.key) # return the attribute directly. No deepcopy
        assert att.shape[1] == len(self.max_thresholds), f"The threshold list does not match the input shape. Threshold : {len(self.thresholds)} vs {att.shape[0]} for data."

        # Need to use att.clamp_(..) to do in-place modification, 
        # torch.clamp(att, ..) points to a new tensor
        att.clamp_(min=self.min_thresholds, max=self.max_thresholds)

        return data