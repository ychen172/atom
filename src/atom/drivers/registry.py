"""
Record all configuration-to-class matchings
"""

#### Flow field providers
from atom.providers.flow_field import FlowFieldBase
FLOWFIELD_LOOKUP = {'FlowFieldBase': FlowFieldBase}

#### Modules
from atom.modules.heating_evaporation import HeatingEvaporation
MODULES_LOOKUP = {'HeatingEvaporation': HeatingEvaporation}

#### Models
from atom.models.droplet_variation import DropletVariationBase
from atom.models.film_transfer import FilmTransferBase, FilmTransferSpalding
MODELS_LOOKUP = {'DropletVariationBase':  DropletVariationBase,\
                 'FilmTransferBase': FilmTransferBase, 'FilmTransferSpalding': FilmTransferSpalding}