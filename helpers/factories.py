from models_noisy.qnn_swap_original import QNNSwapOriginal as QNNSwapOriginalNoisy
from models_noisy.qnn_swap_original_zz import QNNSwapOriginalZZ as QNNSwapOriginalZZNoisy
from models_noisy.qnn_swap_original_z import QNNSwapOriginalZ as QNNSwapOriginalZNoisy
from models_noisy.qnn_overlap import QNNDirectOverlap as QNNDirectOverlapNoisy
from models_noisy.qnn_overlap_z import QNNDirectOverlapZ as QNNDirectOverlapZNoisy
from models_noisy.qnn_overlap_zz import QNNDirectOverlapZZ as QNNDirectOverlapZZNoisy
from models_noisy.qnn_swap_original_separate import QNNSwapOriginalSeparate as QNNSwapOriginalSeparateNoisy
from models_ansatz.joint_ansatz import JointAnsatzNN
from models_ansatz.joint_ansatz_parity import JointAnsatzk_Parity
from models_ansatz.variational_ansatz import VariationalAnsatz

def get_model(model_name, **cl_args):
    if model_name == 'qnn_swap_original':
        model = QNNSwapOriginalNoisy(**cl_args)
    elif model_name == 'qnn_swap_original_zz':
        model = QNNSwapOriginalZZNoisy(**cl_args)
    elif model_name == 'qnn_swap_original_z':
        model = QNNSwapOriginalZNoisy(**cl_args)
    elif model_name == 'qnn_overlap':
        model = QNNDirectOverlapNoisy(**cl_args)
    elif model_name == 'qnn_overlap_z':
        model = QNNDirectOverlapZNoisy(**cl_args)
    elif model_name == 'qnn_overlap_zz':
        model = QNNDirectOverlapZZNoisy(**cl_args)
    elif model_name == 'qnn_swap_original_separate':
        model = QNNSwapOriginalSeparateNoisy(**cl_args)
    elif model_name.startswith('joint_ansatz_nn'):
        model = JointAnsatzNN(**cl_args)
    elif model_name == 'variational_ansatz':
        model = VariationalAnsatz(**cl_args)
    else:
        raise ValueError('model_name not recognized')
    return model