import inspect

from rabbit import common

# dictionary with class name and the corresponding filename where it is defined
baseline_regularizations = {
    "SVD": "svd",
    "InSituEfficiencyBound": "insitu",
}


def load_regularizer(class_name, *args, **kwargs):
    regularization = common.load_class_from_module(
        class_name, baseline_regularizations, base_dir="rabbit.regularization"
    )
    if "indata" in kwargs:
        params = inspect.signature(regularization.__init__).parameters
        accepts_indata = "indata" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if not accepts_indata:
            kwargs = {k: v for k, v in kwargs.items() if k != "indata"}
    return regularization(*args, **kwargs)
