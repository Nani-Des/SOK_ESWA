from typing import Dict, List, Tuple, Optional
import torch
import numpy as np
import copy
from torch.utils.data import DataLoader

# --- Component Imports ---

# Datasets
from ..datasets.gtsrb import GTSRBDataset
from ..datasets.cifar10 import CIFAR10Dataset
from ..datasets.mnist import MNISTDataset
from ..datasets.femnist import FEMNISTDataset
from ..datasets.adapter import DatasetAdapter
from ..datasets.flwr_shakespeare import FlwrShakespeareDataset
from ..datasets.newsgroups import NewsgroupsDataset
from ..datasets.sentiment140 import Sentiment140Dataset

# Models
from ..models.gtsrb import GTSRB_CNN
from ..models.cifar import CifarNetGN
from ..models.mnist import MNISTNet 
from ..models.mnist import EMNIST_CNN 
from ..models.unet import UNet, FEMNISTAutoencoder
from ..models.nlp import LSTMModel
from ..models.nlp import SentimentLSTM



# Core FL Components
from ..fl.client import BaseClient, BenignClient
from ..fl.fedprox_client import FedProxClient
from ..fl.server import FedAvgAggregator
from ..fl.server import FedOptAggregator

# Attack Components
from ..attacks.neurotoxin_client import NeurotoxinClient
from ..attacks.a3fl_client import A3FLClient
# --- ADD TDFedClient import ---
from ..attacks.tdfed_client import TDFedClient
from ..attacks.triggers.a3fl import A3FLTrigger
from ..attacks.triggers.patch_trigger import PatchTrigger
from ..attacks.triggers.iba import IBATrigger
from ..attacks.iba_client import IBAClient
from ..attacks.darkfed import DarkFedClient
from ..attacks.mr_client import ModelReplacementClient

# Defense Components
from ..defenses.krum import MKrumServer
from ..defenses.flame import FlameServer
from ..defenses.clip_dp import NormClippingServer
from ..defenses.deepsight import DeepSightServer
from ..defenses.leadfl_client import LeadFLClient
from ..defenses.const import NUM_CLASSES
from ..defenses.trimmed_mean import TrimmedMeanServer, MedianServer
from ..defenses.wasserstein_defense import WassersteinDefense

def get_data_and_model(data_config: Dict) -> Tuple[DatasetAdapter, torch.nn.Module]: 
    """Returns the appropriate dataset adapter and model instance."""
    dataset_name = data_config.get('dataset_name', 'gtsrb') 
    root = data_config.get('root', 'data')
    download = data_config.get('download', True) 

    if dataset_name == '20newsgroups':
        adapter = NewsgroupsDataset(root=data_config.get('root', 'data'))
        adapter.setup()
        
        # Reuse the SentimentLSTM but with 20 output classes
        model = SentimentLSTM(
            vocab_size=adapter.get_vocab_size(), 
            embedding_dim=100, 
            hidden_dim=256, 
            output_dim=20,    # 20 Classes for Newsgroups
            n_layers=2,
            dropout=0.5
        )
    elif dataset_name == 'sentiment140':
        adapter = Sentiment140Dataset(root=data_config.get('root', 'data/sentiment140'))
        adapter.setup()
        model = SentimentLSTM(
            vocab_size=len(adapter.word2idx),
            embedding_dim=100,
            hidden_dim=256,
            output_dim=2,
            n_layers=2,
            bidirectional=True,  # Ensure this matches training
            dropout=0.5
        )
    elif dataset_name == 'flwr_shakespeare':
        adapter = FlwrShakespeareDataset(root=data_config.get('root', 'data'))
        model = LSTMModel(
            vocab_size=81, 
            embedding_dim=8, 
            hidden_dim=256, 
            num_layers=2
            )
    elif dataset_name.lower() == 'gtsrb':
        adapter = GTSRBDataset(root, download)
        model = GTSRB_CNN(num_classes=43)
    elif dataset_name.lower() == 'cifar10':
        adapter = CIFAR10Dataset(root, download)
        model = CifarNetGN(num_classes=10)
    elif dataset_name.lower() == 'mnist':
        adapter = MNISTDataset(root, download)
        model = MNISTNet() 
    elif dataset_name.lower() == 'femnist':
        adapter = FEMNISTDataset(root, download)
        model = EMNIST_CNN(num_classes=62)
    else:
        raise NotImplementedError(f"Dataset {dataset_name} not implemented")

    return adapter, model

def select_clients(client_list: List, num_selected_clients: int, selection_strat: str = "random") -> List: 
    """
    Selects a subset of clients for the training round.
    Note: 'selection_strat' is a placeholder for future strategies.
    """
    if not client_list: return []

    if selection_strat.lower() != "random":
        print(f"Warning: Selection strategy '{selection_strat}' not implemented. Defaulting to 'random'.")

    num_to_select = min(num_selected_clients, len(client_list))
    chosen_clients = np.random.choice(client_list, num_to_select, replace=False)
    return list(chosen_clients)


def get_server_instance(config: Dict, model, test_loader, device):
    """
    Factory function to create the server instance.
    Includes defense mechanisms.
    """
    fl_params = config.get('fl_params', {})
    defense_cfg = config.get('defense_params', {})
    defense_enabled = defense_cfg.get('enabled', False) 
    defense_name = defense_cfg.get('name', 'none').lower() if defense_enabled else 'none'
    dataset_name = config.get('data_params', {}).get('dataset_name', 'gtsrb').lower()

    logging_kwargs = {
        'output_dir': config.get("output_dir", "results"),
        'experiment_name': config.get('experiment_name', 'default_exp')
    }

    if defense_enabled:
        if defense_name == 'krum':
            print("Instantiating MKrum server.")
            return MKrumServer(model, test_loader, device, defense_cfg, **logging_kwargs)
        elif defense_name == 'flame':
            print("Instantiating Flame server.")
            return FlameServer(model, test_loader, device, defense_cfg, **logging_kwargs)
        elif defense_name == 'norm_clipping_dp': 
            print("Instantiating Norm Clipping with DP server.")
            return NormClippingServer(model, test_loader, device, defense_cfg, **logging_kwargs)
        elif defense_name == 'deepsight':
            print("Instantiating DeepSight server.")
            defense_cfg['dataset'] = dataset_name
            return DeepSightServer(model, test_loader, device, defense_cfg, **logging_kwargs)
        elif defense_name == 'trimmed_mean':
            print("Instantiating Trimmed Mean server.")
            return TrimmedMeanServer(model, test_loader, device, defense_cfg, **logging_kwargs)
        elif defense_name == 'median':
            print("Instantiating Median server.")
            return MedianServer(model, test_loader, device, defense_cfg, **logging_kwargs)
        elif defense_name == 'wasserstein':
            print("Instantiating Wasserstein defense server.")
            return WassersteinDefense(
                model,
                test_loader,
                device,
                defense_cfg,
                experiment_config=config,
                **logging_kwargs,
            )
        else:
            print(f"Warning: Unknown defense '{defense_name}'. Defaulting to FedAvg server.")
    else: 
        aggregator = fl_params.get('aggregator', 'fedavg').lower()
        if aggregator in ['fedadam', 'fedyogi', 'fedadagrad']:
            print(f"Instantiating {aggregator.capitalize()} server.")
            return FedOptAggregator(
                model, test_loader, device,
                opt_method=aggregator.replace('fed', ''), # extracts 'adam' from 'fedadam'
                server_lr=fl_params.get('server_lr', 1.0),
                betas=tuple(fl_params.get('server_betas', [0.9, 0.99])),
                tau=fl_params.get('server_tau', 1e-3)
            )
        else:
            print(f"Warning: Unknown aggregator '{aggregator}'. Defaulting to FedAvg server.")
        
    print("Instantiating FedAvg server.")
    return FedAvgAggregator(model=model, testloader=test_loader, device=device)


def get_client_instance(
    config: Dict,
    client_id: int,
    train_loader: Optional[DataLoader], 
    model, 
    device
) -> BaseClient: 
    """
    Factory function to create a client instance based on the config.
    Now optimized for potential parallel execution where loader might be None initially.
    """
    attack_cfg = config.get('attack_params', {})
    malicious_ids = set(attack_cfg.get('malicious_client_ids', []))
    training_params = config['training_params']

    dataset_name = config.get('data_params', {}).get('dataset_name', '').lower()

    if 'shakespeare' in dataset_name or 'reddit' in dataset_name:
        ignore_index = 0
    else:
        ignore_index = -100

    # 1. Define all base arguments for any client 
    base_client_args = {
        'id': client_id,
        'trainloader': train_loader, 
        'testloader': None,
        'model': model, 
        'optimizer': training_params.get('optimizer', 'sgd'),
        'lr': training_params.get('lr', 0.01),
        'momentum': training_params.get('momentum', 0.9),
        'weight_decay': training_params.get('weight_decay', 5e-4), 
        'epochs': training_params.get('local_epochs', 1), 
        'device': device,
        'ignore_index': ignore_index
    }

    if attack_cfg.get('enabled') and client_id in malicious_ids:
        attack_name = attack_cfg.get('name')
        print(f"Instantiating malicious client {client_id} for attack: {attack_name}")

        # 2. Create the Trigger object explicitly 
        
        if 'trigger' in attack_cfg:
            raw_trigger_cfg = attack_cfg['trigger']
            # Trigger hyperparameters may sit directly under `trigger:` or nested
            # under `trigger.kwargs:`. Flatten both so either layout is honoured,
            # with any top-level key taking precedence over its nested twin.
            nested_trigger_kwargs = raw_trigger_cfg.get('kwargs', {}) or {}
            trigger_cfg = {
                **nested_trigger_kwargs,
                **{k: v for k, v in raw_trigger_cfg.items() if k != 'kwargs'},
            }
            trigger_name = trigger_cfg.get('name')
            data_cfg = config.get('data_params', {}) 

            img_size_map = {'mnist': (28, 28), 'femnist': (28, 28), 'cifar10': (32, 32), 'gtsrb': (32, 32)}
            channels_map = {'mnist': 1, 'femnist': 1, 'cifar10': 3, 'gtsrb': 3}
            dataset_name_lower = data_cfg.get('dataset_name', 'mnist').lower() 
            image_size = tuple(trigger_cfg.get('image_size', img_size_map.get(dataset_name_lower, (32,32)))) 
            in_channels = trigger_cfg.get('in_channels', channels_map.get(dataset_name_lower, 3)) 
            # With shared_trigger enabled, every malicious client holds a reference
            # to one trigger object, so their per-round optimisations accumulate on a
            # single pattern instead of diverging into one pattern per attacker. This
            # is the colluding-attacker threat model the A3FL paper assumes, and it
            # matches ASR evaluation, which reads the trigger off the first attacker.
            share_trigger = bool(attack_cfg.get('shared_trigger', False))
            trigger_cache = attack_cfg.setdefault('_trigger_cache', {})

            trigger_obj = trigger_cache.get(trigger_name) if share_trigger else None
            if trigger_obj is not None:
                print(f"Reusing shared '{trigger_name}' trigger for client {client_id}.")
            elif trigger_name == 'a3fl':
                trigger_obj = A3FLTrigger(
                    position=tuple(trigger_cfg.get('position', [image_size[0]-4, image_size[1]-4])), 
                    size=tuple(trigger_cfg.get('size', [3, 3])),
                    in_channels=in_channels,
                    image_size=image_size,
                    trigger_epochs=trigger_cfg.get('trigger_epochs', 5),
                    trigger_lr=trigger_cfg.get('trigger_lr', 0.01),
                    lambda_balance=trigger_cfg.get('lambda_balance', 0.1),
                    adv_epochs=trigger_cfg.get('adv_epochs', 10),
                    adv_lr=trigger_cfg.get('adv_lr', 0.01)
                )
            elif trigger_name == 'patch':
                trigger_obj = PatchTrigger(
                    position=tuple(trigger_cfg.get('position', [image_size[0]-4, image_size[1]-4])), 
                    size=tuple(trigger_cfg.get('size', [3, 3])),
                    color=tuple(trigger_cfg.get('color', [1.0]*in_channels)) 
                )
            elif trigger_name == 'iba':
                if in_channels == 1:
                    unet_gen = FEMNISTAutoencoder(in_channel=in_channels, out_channel=in_channels)
                else:
                    unet_gen = UNet(in_channel=in_channels, out_channel=in_channels)
                trigger_obj = IBATrigger(
                    unet_model=unet_gen,
                    alpha=trigger_cfg.get('alpha', 0.2),
                    lambda_noise=trigger_cfg.get('lambda_noise', 0.01)
                )
            else:
                 print(f"Warning: Unknown trigger name '{trigger_name}'. Trigger object will be None.")

            if share_trigger and trigger_obj is not None:
                trigger_cache[trigger_name] = trigger_obj


        # Prepare config dict to pass to the malicious client constructor
        malicious_config = copy.copy(attack_cfg) 
        malicious_config['trigger'] = trigger_obj
        malicious_config['seed'] = config.get('seed', 42)

        # 3. Create Malicious Client 
        if attack_name == 'neurotoxin':
            return NeurotoxinClient(attack_config=malicious_config, **base_client_args)
        elif attack_name == 'a3fl':
            return A3FLClient(attack_config=malicious_config, **base_client_args)
        elif attack_name == 'iba':
            return IBAClient(attack_config=malicious_config, **base_client_args)
        elif attack_name == 'tdfed':
            return TDFedClient(attack_config=malicious_config, **base_client_args)
        elif attack_name == 'darkfed': 
            return DarkFedClient(attack_config=malicious_config, **base_client_args)
        elif attack_name == 'model_replacement' or attack_name == 'mr':
            return ModelReplacementClient(attack_config=malicious_config, **base_client_args)
        else:
            # Fallback or error for unknown attack
             print(f"Warning: Unknown attack name '{attack_name}' for malicious client {client_id}. Creating BenignClient instead.")
             return BenignClient(**base_client_args) 
    
    defense_cfg = config.get('defense_params', {})
    defense_name = defense_cfg.get('name', 'none').lower()
    client_defense = defense_cfg.get('client_defense', 'none').lower() # NEW KEY
    
    # Enable LeadFL if it is the main name OR explicitly set as client_defense
    if defense_cfg.get('enabled', False):
        if defense_name == 'leadfl' or client_defense == 'leadfl':
            return LeadFLClient(
                defense_config=defense_cfg,
                **base_client_args
            )
        
        fedprox_mu = training_params.get('fedprox_mu', 0.0)
        if fedprox_mu > 0.0:
            print(f"Instantiating FedProx client {client_id} with mu={fedprox_mu}.")
            return FedProxClient(mu=fedprox_mu, **base_client_args)  
    return BenignClient(**base_client_args)
