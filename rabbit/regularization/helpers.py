import inspect

from rabbit import common

# dictionary with class name and the corresponding filename where it is defined
baseline_regularizations = {
    "SVD": "svd",
    "InSituEfficiencyBound": "insitu",
}


def regularizer_option_names(class_name):
    """Return optional keyword parameter names accepted by a regularizer's ``__init__``.

    Returns ``None`` if ``__init__`` accepts arbitrary ``**kwargs``, otherwise
    a set of accepted keyword names excluding ``self``, ``mapping``, ``dtype``,
    and ``indata``.
    """
    regularization = common.load_class_from_module(
        class_name, baseline_regularizations, base_dir="rabbit.regularization"
    )
    params = inspect.signature(regularization.__init__).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    reserved = {"self", "mapping", "dtype", "indata"}
    return {
        name
        for name, p in params.items()
        if name not in reserved
        and p.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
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
