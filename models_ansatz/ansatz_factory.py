from torch import nn
from models_ansatz.ansatz_unitary_pytorch import PyTorchEfficientSU2, PyTorchRealAmplitudes, VthetaXY, VthetaZ, VthetaIQP, IntraRegZZ, IntraRegXY


def make_ansatz(spec, n_qubits, theta_init=None, trainable_theta=True):
    """Instantiate a single ansatz block from a spec dict.
    
    Args:
        spec: dict with 'type' key and optional per-ansatz params
              e.g. {"type": "VthetaXY", "theta_init": "pi/4"}
        n_qubits: number of qubits the ansatz acts on
        theta_init: optional parameter init (overrides spec defaults)
        trainable_theta: whether parameters are trainable (global default)
    """
    atype = spec['type']
    # Prefer per-ansatz trainable_theta if in spec
    trainable = spec.get('trainable_theta', trainable_theta)
    
    if atype == 'EfficientSU2':
        reps_inner = spec.get('reps', 1)
        return PyTorchEfficientSU2(n_qubits, reps=reps_inner,
                                   theta_init=theta_init, trainable_theta=trainable)
    elif atype == 'RealAmplitudes':
        reps_inner = spec.get('reps', 1)
        return PyTorchRealAmplitudes(n_qubits, reps=reps_inner,
                                     theta_init=theta_init, trainable_theta=trainable)
    elif atype == 'VthetaXY':
        init = spec.get('theta_init', theta_init)
        return VthetaXY(n_qubits, theta_init=init, trainable_theta=trainable)
    elif atype == 'VthetaZ':
        init = spec.get('theta_init', theta_init)
        within = spec.get('within', True)
        return VthetaZ(n_qubits, theta_init=init, trainable_theta=trainable, include_within=within)
    elif atype == 'IntraRingZZ':
        return IntraRegZZ(n_qubits, theta_init=theta_init, trainable_theta=trainable, topology='ring', include_single_z=True)
    elif atype == 'IntraRingXY':
        return IntraRegXY(n_qubits, theta_init=theta_init, trainable_theta=trainable, topology='ring')
    elif atype == 'IntraZ':
        topo = spec.get('topology', 'ring')
        single = spec.get('include_single_z', True)
        return IntraRegZZ(n_qubits, theta_init=theta_init, trainable_theta=trainable, topology=topo, include_single_z=single)
    elif atype == 'IntraXY':
        topo = spec.get('topology', 'ring')
        return IntraRegXY(n_qubits, theta_init=theta_init, trainable_theta=trainable, topology=topo)
    elif atype == 'IntraLinearZZ':
        return IntraRegZZ(n_qubits, theta_init=theta_init, trainable_theta=trainable, topology='linear')
    elif atype == 'IntraLinearXY':
        return IntraRegXY(n_qubits, theta_init=theta_init, trainable_theta=trainable, topology='linear')
    elif atype == 'IntraRegZZ':
        topo = spec.get('topology', 'all2all')
        single = spec.get('include_single_z', False)
        return IntraRegZZ(n_qubits, theta_init=theta_init, trainable_theta=trainable, topology=topo, include_single_z=single)
    elif atype == 'IntraRegXY':
        topo = spec.get('topology', 'all2all')
        return IntraRegXY(n_qubits, theta_init=theta_init, trainable_theta=trainable, topology=topo)
    elif atype == 'VthetaIQP':
        return VthetaIQP(n_qubits, theta_init=theta_init, trainable_theta=trainable)
    else:
        raise ValueError(f"Unknown ansatz type: {atype}")


def build_ansatz_list(ansatz=None, ansatz_list=None, reps=1, **ansatz_kwargs):
    """Convert legacy ansatz/reps or new ansatz_list into a list of spec dicts.
    
    Legacy: ansatz='EfficientSU2', reps=2  → [{"type":"EfficientSU2"}, {"type":"EfficientSU2"}]
    New:    ansatz_list=[{"type":"VthetaXY","theta_init":"pi/4"}, {"type":"VthetaZ","theta_init":"zero"}]
    """
    if ansatz_list is not None:
        return ansatz_list
    if ansatz is None:
        return []
    # Legacy: replicate the same ansatz spec `reps` times
    spec = {'type': ansatz}
    return [spec] * reps


def build_ansatz_modules(specs, n_qubits, theta_init=None, trainable_theta=True):
    """Build nn.ModuleList from a list of ansatz spec dicts."""
    return nn.ModuleList([
        make_ansatz(spec, n_qubits, theta_init=theta_init, trainable_theta=trainable_theta)
        for spec in specs
    ])
