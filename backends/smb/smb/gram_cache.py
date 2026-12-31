"""Verified, immutable frozen-carrier statistics. No hidden states are persisted."""
from __future__ import annotations

import torch

from .common import clean, digest, read, save, sha, tensors, write


class GramCache:
    """One block at a time. Keys intentionally exclude roles, experts and solver settings."""

    def __init__(self, state, block, anchor):
        settings = state['config']['settings']
        options = settings.get('cads_flow') or settings.get('invspec')
        if not options or anchor is None or options.get('anchor_mode') != 'anchor':
            raise ValueError('Gram cache requires a frozen carrier')
        self.directory = clean(options['gram_cache_dir'])
        self.block = block
        self.encoded = state['encoded']
        self.counts = {'gram_cache_hits': 0, 'gram_cache_misses': 0}
        sources = state.get('sources', [])
        index = 0 if clean(options['anchor_model']) == clean(state['config']['base_path']) else -1
        weights = sources[index].get('weight_sha256') if sources else None
        if not weights:
            if not state.get('fixture_only'):
                raise ValueError('missing frozen carrier hashes')
            files = sorted(set(anchor.weight_map.values()) if hasattr(anchor, 'weight_map')
                           else {spec['file'] for spec in anchor.specs.values()})
            weights = digest([anchor.specs, {name: sha(anchor.root / name) for name in files}])
        self.identity = {
            'version': 1, 'carrier_weight_sha256': weights,
            # The Base provides the runtime architecture even for external anchors.
            'base_config': sources[0].get('assets', {}).get('config.json') if sources else None,
            'excluded_prefixes': list(getattr(anchor, 'exclude_prefixes', ())),
            'block_name': block['name'], 'linear_keys': block['linear_keys'],
            **{k: options[k] for k in ('gram_mode', 'max_positions_per_prompt')},
            **{k: settings[k] for k in ('max_pixels', 'max_input_tokens', 'dtype', 'attention')},
            'gram_tail_tokens': settings.get('gram_tail_tokens') if block.get('table') else None,
        }
        self.shapes = {}
        self.slices_3d = {}
        for key in block['linear_keys']:
            spec_shape = anchor.specs[key]['shape']
            if len(spec_shape) == 3:
                num_slices, _out, width = spec_shape
                self.shapes[key] = (width, width)
                self.slices_3d[key] = int(num_slices)
                continue
            out, width = spec_shape
            if block.get('table') and key.endswith('embed_tokens.weight'):
                shape = (out,)
            elif block.get('table') and key.endswith('pos_embed.weight'):
                shape = (out, out)
            else:
                shape = (width, width)
            self.shapes[key] = shape

    def key(self, rows):
        return digest(dict(self.identity, inputs=[self.encoded[r['id']]['sha256'] for r in rows]))

    def path(self, key):
        return self.directory / key[:2] / (key + '.safetensors')

    def load(self, rows):
        key = self.key(rows)
        path = self.path(key)
        marker = clean(path.with_suffix('.json'))
        if not marker.is_file():
            self.counts['gram_cache_misses'] += 1
            return None
        metadata = read(marker)
        checksum = metadata.pop('metadata_sha256', None)
        if (checksum != digest(metadata) or metadata.get('cache_key') != key
                or metadata.get('block_name') != self.block['name']):
            raise ValueError('Gram cache metadata mismatch: ' + key)
        values = tensors(path, metadata['safetensors_sha256'])
        if any(set(part) != set(self.shapes) for part in (metadata['tokens'], metadata['prompts'])):
            raise ValueError('Gram cache inventory mismatch: ' + key)
        routed_meta = metadata.get('routed_slices', {})
        if not isinstance(routed_meta, dict) or set(routed_meta) != set(self.slices_3d):
            raise ValueError('Gram cache inventory mismatch: ' + key)
        expected_tensor_keys = set(self.shapes) - set(self.slices_3d)
        for name, num_slices in self.slices_3d.items():
            routed = routed_meta[name]
            if (not isinstance(routed, list)
                    or any(type(idx) is not int or not 0 <= idx < num_slices for idx in routed)
                    or len(set(routed)) != len(routed)):
                raise ValueError('invalid Gram cache routed slices: ' + key)
            expected_tensor_keys.update(f'{name}__slice_{idx}' for idx in routed)
        if set(values) != expected_tensor_keys:
            raise ValueError('Gram cache inventory mismatch: ' + key)
        stats = {}
        for name, shape in self.shapes.items():
            tokens, prompts = metadata['tokens'][name], metadata['prompts'][name]
            if (type(tokens) is not int or type(prompts) is not int
                    or tokens < 0 or not 0 <= prompts <= len(rows)):
                raise ValueError('invalid Gram cache entry: ' + key)
            if name in self.slices_3d:
                routed = routed_meta[name]
                grams_per_slice = [None] * self.slices_3d[name]
                for idx in routed:
                    value = values[f'{name}__slice_{idx}']
                    if value.dtype != torch.float32 or tuple(value.shape) != shape:
                        raise ValueError('invalid Gram cache entry: ' + key)
                    grams_per_slice[idx] = value
                stats[name] = dict(grams_per_slice=grams_per_slice, tokens=tokens, prompts=prompts,
                                   active_routed_slices=len(routed))
            else:
                value = values[name]
                if value.dtype != torch.float32 or tuple(value.shape) != shape:
                    raise ValueError('invalid Gram cache entry: ' + key)
                stats[name] = dict(gram=value, tokens=tokens, prompts=prompts)
        self.counts['gram_cache_hits'] += 1
        return stats

    def store(self, rows, stats):
        key = self.key(rows)
        path = self.path(key)
        # Both publishers use temp + fsync + atomic no-clobber link. Concurrent
        # writers must agree byte for byte. JSON commits the pair last.
        payload, routed_slices = {}, {}
        for name, item in stats.items():
            if name in self.slices_3d:
                routed = []
                for idx, gram in enumerate(item['grams_per_slice']):
                    if gram is not None:
                        payload[f'{name}__slice_{idx}'] = gram
                        routed.append(idx)
                routed_slices[name] = routed
            else:
                payload[name] = item['gram']
        checksum = save(path, payload)
        metadata = dict(cache_key=key, block_name=self.block['name'], safetensors_sha256=checksum,
                        tokens={name: item['tokens'] for name, item in stats.items()},
                        prompts={name: item['prompts'] for name, item in stats.items()})
        if routed_slices:
            metadata['routed_slices'] = routed_slices
        write(path.with_suffix('.json'), dict(metadata, metadata_sha256=digest(metadata)))


def for_block(state, block, anchor):
    settings = state['config']['settings']
    options = settings.get('cads_flow') or settings.get('invspec') or {}
    scope = state['config'].get('parameter_scope_policy', {})
    if block.get('table') and set(block['linear_keys']) <= set(scope.get('expert_mean_keys', ())):
        return None
    if options.get('gram_cache_dir'):
        return GramCache(state, block, anchor)
    return None
