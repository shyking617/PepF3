"""
# Available Modules
Available modules are listed in the `pepf3.models.modules.MODULES` dictionary.
They can also be found by searching for 'FID' in the documentation's search bar.
"""

from .potential import Potential
from .modules import register_potential_module, get_modules_documentation, available_potential_modules,MODULES
