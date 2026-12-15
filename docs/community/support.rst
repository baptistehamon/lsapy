.. _support-policy:

Support Policy
==============

Backward Compatibility
----------------------

*lsapy* maintainers strive to maintain backward compatibility of the public API. While breaking changes may be introduced
as part of the improvement of the library in future versions, we will try to communicate about these changes many releases
in advance (using `FutureWarning`) to let users have time to adapt their code.

Python Ecosystem Compatibility
------------------------------

*lsapy* closely follows the compatibility of its main dependencies (*numpy*, *pandas*, and *xarray*) with the Python ecosystem,
and tries to follow the `*NumPy* Enhancement Proposal (NEP) 29 <https://numpy.org/neps/nep-0029-deprecation_policy.html#detailed-description>`_
or `Scientific Python Ecosystem Compatibility (SPEC) 0 <https://scientific-python.org/specs/spec-0000/>`_ recommendations.
The support for a Python version is dropped when security updates are no longer provided by the Python Software Foundation
(information available `here <https://devguide.python.org/versions/>`_), when it is no longer supported by the main dependencies,
or when the maintainers of *lsapy* consider that the support for this version would block the development of the library.
