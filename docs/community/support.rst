.. _support-policy:

Support Policy
==============

Backward Compatibility
----------------------

_lsapy_ maintainers strive to maintain backward compatibility of the public API. While breaking changes may be introduced
as part of the improvement of the library in future versions, we will try to communicate about these changes many releases
in advance (using `FutureWarning`) to let users have time to adapt their code.

Python Ecosystem Compatibility
------------------------------

_lsapy_ closely follows the compatibility of its main dependencies (_numpy_, _scipy_, _pandas_, and _xarray_) with the Python ecosystem,
and tries to follow the [_NumPy_ Enhancement Proposal (NEP) 29](https://numpy.org/neps/nep-0029-deprecation_policy.html#detailed-description)
or [Scientific Python Ecosystem Compatibility (SPEC) 0](https://scientific-python.org/specs/spec-0000/) recommendations.
The support for a Python version is dropped when security updates are no longer provided by the Python Software Foundation
(information available [here](https://devguide.python.org/versions/)), when it is no longer supported by the main dependencies,
or when the maintainers of _lsapy_ consider that the support for this version would block the development of the library.
