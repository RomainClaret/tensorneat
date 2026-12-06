import warnings

import jax
from jax import vmap, numpy as jnp
import numpy as np
import sympy as sp

from .base import BaseGenome
from .gene import DefaultNode, DefaultConn
from .operations import DefaultMutation, DefaultCrossover, DefaultDistance
from .utils import (
    build_padded_inbound_adj,
    extract_gene_attrs,
    map_conn_endpoints,
    non_input_order,
    unflatten_conns,
)

from tensorneat.common import (
    topological_sort,
    topological_sort_flat,
    topological_sort_python,
    find_useful_nodes,
    I_INF,
    attach_with_inf,
    ACT,
    AGG,
)


class DefaultGenome(BaseGenome):
    """Default genome class, with the same behavior as the NEAT-Python"""

    network_type = "feedforward"

    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        max_nodes=50,
        max_conns=100,
        node_gene=DefaultNode(),
        conn_gene=DefaultConn(),
        mutation=DefaultMutation(),
        crossover=DefaultCrossover(),
        distance=DefaultDistance(),
        output_transform=None,
        input_transform=None,
        init_hidden_layers=(),
        max_in_degree=None,
    ):

        super().__init__(
            num_inputs,
            num_outputs,
            max_nodes,
            max_conns,
            node_gene,
            conn_gene,
            mutation,
            crossover,
            distance,
            output_transform,
            input_transform,
            init_hidden_layers,
        )

        if max_in_degree is not None:
            if not isinstance(max_in_degree, (int, np.integer)):
                raise TypeError("max_in_degree must be an integer or None")
            max_in_degree = int(max_in_degree)
            if max_in_degree < 1:
                raise ValueError("max_in_degree must be greater than or equal to 1")
            if max_in_degree > max_nodes:
                raise ValueError(
                    f"max_in_degree={max_in_degree} exceeds max_nodes={max_nodes}"
                )

            initial_source_widths = [num_inputs] + list(init_hidden_layers)
            initial_max_in_degree = max(initial_source_widths, default=0)
            if initial_max_in_degree > max_in_degree:
                raise ValueError(
                    "The initial topology requires inbound degree "
                    f"{initial_max_in_degree}, which exceeds "
                    f"max_in_degree={max_in_degree}"
                )

        self.max_in_degree = max_in_degree

    def transform(self, state, nodes, conns):
        if self.max_in_degree is not None:
            src_rows, dst_rows, valid = map_conn_endpoints(nodes, conns)
            seqs = topological_sort_flat(nodes, src_rows, dst_rows, valid)
            adj_conns, overflow = build_padded_inbound_adj(
                src_rows,
                dst_rows,
                valid,
                self.max_nodes,
                self.max_in_degree,
            )
            return seqs, nodes, conns, adj_conns, src_rows, overflow

        u_conns = unflatten_conns(nodes, conns)
        conn_exist = u_conns != I_INF

        seqs = topological_sort(nodes, conn_exist)

        return seqs, nodes, conns, u_conns

    def forward(self, state, transformed, inputs):
        """The network's outputs for ``inputs``.

        The loop walks the topological order without its input nodes, whose values are set before
        it. Evaluated, it stops at the order's end, as it did before gradient support: under vmap,
        at the longest order among the genomes batched together rather than after max_nodes steps,
        which made vmapped queries of small genomes several times slower. Differentiated in reverse
        mode, the same steps run a fixed number of times (reverse-mode autodiff cannot go through a
        while_loop): a custom VJP, so ``jax.grad`` through ``forward`` and ``grad`` work as before,
        under vmap too, and both loops give the same values. Forward-mode differentiation
        (``jax.jvp``) of ``forward`` is not supported.
        """

        def fixed(state, transformed, inputs):
            return self._forward(state, transformed, inputs, differentiable=True)

        @jax.custom_vjp
        def stop_early(state, transformed, inputs):
            return self._forward(state, transformed, inputs, differentiable=False)

        def stop_early_fwd(state, transformed, inputs):
            out = self._forward(state, transformed, inputs, differentiable=False)
            return out, (state, transformed, inputs)

        def fixed_length_bwd(primals, cotangent):
            # the pullback of the fixed loop at the same point: zero cotangents (float0) for the
            # integer inputs, the topological order and the connection indices
            return jax.vjp(fixed, *primals)[1](cotangent)

        stop_early.defvjp(stop_early_fwd, fixed_length_bwd)
        return stop_early(state, transformed, inputs)

    def _over_order(self, update, ini_vals, order, differentiable):
        """``values = update(i, values)`` for each node ``i`` of ``order``, a topological order without
        its input nodes, then I_INF.

        Evaluated, a while loop stops at the first I_INF, so ``update`` never sees one; vmapped, the
        loop keeps the lanes that stopped as they were. Differentiated, a fixed loop runs as many
        steps as there can be non-input nodes, and an I_INF step changes nothing.
        """
        if differentiable:
            def guarded(idx, values):
                i = order[idx]
                return jax.lax.cond(i != I_INF, lambda: update(i, values), lambda: values)

            steps = self.max_nodes - len(self.input_idx)
            return jax.lax.fori_loop(0, steps, guarded, ini_vals)

        def unfinished(carry):
            idx, _ = carry
            return (idx < self.max_nodes) & (order[idx] != I_INF)

        def step(carry):
            idx, values = carry
            return idx + 1, update(order[idx], values)

        return jax.lax.while_loop(unfinished, step, (0, ini_vals))[1]

    def _sums_with_default_genes(self):
        """Whether the genes are DefaultNode and DefaultConn and every aggregation option is sum."""
        return (
            type(self.node_gene) is DefaultNode
            and type(self.conn_gene) is DefaultConn
            and all(f is AGG.sum for f in self.node_gene.aggregation_options)
        )

    def _summing_node(self, attrs, weights, values, valid_mask, is_output_node):
        """DefaultNode.forward of DefaultConn.forward's outputs, when the aggregation is sum.

        DefaultConn takes a NaN input or weight as 0, and the masked sum leaves out every input that
        is not valid (no connection, or a NaN source), so the sum of the valid inputs times their
        weights, NaN weights as 0, is the same value. It takes one select per input where
        DefaultConn and the masked sum take two, and no check for a node without a valid input (its
        value is kept by the caller then). Its products are NaN where a source is NaN, so its
        gradient is not NaN-safe: evaluation only.

        The activation is computed as a vmap over genomes turns DefaultNode's cond and switch into
        code: every option computed, one selected (the index clamped as ``lax.switch`` clamps it,
        -1 the identity, as in ``apply_activation``), and the output node's skip a select. So a
        genome's outputs have the same bits whether or not its forward is batched with other
        genomes'; a real switch, run on one genome, rounded a few vector-tail positions otherwise.
        """
        bias, res, _, act = attrs
        safe_weights = jnp.where(jnp.isnan(weights), 0.0, weights)
        total = jnp.sum(values * safe_weights, axis=0, where=valid_mask, initial=0)
        z = bias + res * total
        options = self.node_gene.activation_options
        index = jnp.asarray(act, dtype=jnp.int32)
        branches = [function(z) for function in options]
        activated = jax.lax.select_n(jnp.clip(index, 0, len(branches) - 1), *branches)
        activated = jnp.where(index == -1, z, activated)
        return jnp.where(is_output_node, z, activated)

    def _forward(self, state, transformed, inputs, differentiable):
        if self.max_in_degree is not None:
            return self._forward_padded(state, transformed, inputs, differentiable)

        if self.input_transform is not None:
            inputs = self.input_transform(inputs)

        cal_seqs, nodes, conns, u_conns = transformed
        order = non_input_order(cal_seqs, self.input_idx)

        ini_vals = jnp.full((self.max_nodes,), jnp.nan)
        ini_vals = ini_vals.at[self.input_idx].set(inputs)
        nodes_attrs = vmap(extract_gene_attrs, in_axes=(None, 0))(self.node_gene, nodes)
        conns_attrs = vmap(extract_gene_attrs, in_axes=(None, 0))(self.conn_gene, conns)
        # evaluated with default genes that sum their inputs, the shorter step (same values)
        summing = not differentiable and self._sums_with_default_genes()

        def update(i, values):
            conn_indices = u_conns[:, i]
            valid_mask = (conn_indices != I_INF) & ~jnp.isnan(values)
            hit_attrs = attach_with_inf(conns_attrs, conn_indices)
            is_output_node = jnp.isin(nodes[i, 0], self.output_idx)

            if summing:
                z = self._summing_node(
                    nodes_attrs[i], hit_attrs[:, 0], values, valid_mask, is_output_node
                )
            else:
                ins = vmap(self.conn_gene.forward, in_axes=(None, 0, 0))(
                    state, hit_attrs, values
                )
                z = self.node_gene.forward(
                    state,
                    nodes_attrs[i],
                    ins,
                    is_output_node=is_output_node,
                    valid_mask=valid_mask,
                )

            # a select, not a cond: vmapped, a cond selects between whole value arrays,
            # and XLA then rounds the node's value differently with the batch shape
            has_valid = jnp.any(valid_mask)
            return values.at[i].set(jnp.where(has_valid, z, values[i]))

        vals = self._over_order(update, ini_vals, order, differentiable)

        if self.output_transform is None:
            return vals[self.output_idx]
        else:
            return self.output_transform(vals[self.output_idx])

    def _forward_padded(self, state, transformed, inputs, differentiable=False):
        if self.input_transform is not None:
            inputs = self.input_transform(inputs)

        cal_seqs, nodes, conns, adj_conns, src_rows, overflow = transformed
        order = non_input_order(cal_seqs, self.input_idx)

        def overflow_output():
            return jnp.full((self.num_outputs,), jnp.nan)

        def calculate_output():
            ini_vals = jnp.full((self.max_nodes,), jnp.nan)
            ini_vals = ini_vals.at[self.input_idx].set(inputs)
            nodes_attrs = vmap(extract_gene_attrs, in_axes=(None, 0))(
                self.node_gene, nodes
            )
            conns_attrs = vmap(extract_gene_attrs, in_axes=(None, 0))(
                self.conn_gene, conns
            )

            def update(i, values):
                conn_rows = adj_conns[i]
                filled = conn_rows != I_INF
                safe_conn_rows = jnp.where(filled, conn_rows, 0)
                source_rows = src_rows[safe_conn_rows]
                safe_source_rows = jnp.where(filled, source_rows, 0)

                source_values = values[safe_source_rows]
                valid_mask = filled & ~jnp.isnan(source_values)
                safe_source_values = jnp.where(valid_mask, source_values, 0.0)
                conn_attrs = conns_attrs[safe_conn_rows]
                node_inputs = vmap(self.conn_gene.forward, in_axes=(None, 0, 0))(
                    state, conn_attrs, safe_source_values
                )

                value = self.node_gene.forward(
                    state,
                    nodes_attrs[i],
                    node_inputs,
                    is_output_node=jnp.isin(nodes[i, 0], self.output_idx),
                    valid_mask=valid_mask,
                )
                # a select, not a cond, as in _forward
                return values.at[i].set(jnp.where(jnp.any(valid_mask), value, values[i]))

            values = self._over_order(update, ini_vals, order, differentiable)
            output = values[self.output_idx]
            if self.output_transform is not None:
                output = self.output_transform(output)
            return output

        return jax.lax.cond(overflow, overflow_output, calculate_output)

    def network_dict(self, state, nodes, conns):
        network = super().network_dict(state, nodes, conns)
        topo_order, topo_layers = topological_sort_python(
            set(network["nodes"]), set(network["conns"])
        )
        network["topo_order"] = topo_order
        network["topo_layers"] = topo_layers
        network["useful_nodes"] = find_useful_nodes(
            set(network["nodes"]), 
            set(network["conns"]), 
            set(self.output_idx)
        )
        return network

    def sympy_func(
        self,
        state,
        network,
        sympy_input_transform=None,
        sympy_output_transform=None,
        backend="jax",
    ):

        assert backend in ["jax", "numpy"], "backend should be 'jax' or 'numpy'"

        if sympy_input_transform is None and self.input_transform is not None:
            warnings.warn(
                "genome.input_transform is not None but sympy_input_transform is None!"
            )

        if sympy_input_transform is None:
            sympy_input_transform = lambda x: x

        if sympy_input_transform is not None:
            if not isinstance(sympy_input_transform, list):
                sympy_input_transform = [sympy_input_transform] * self.num_inputs

        if sympy_output_transform is None and self.output_transform is not None:
            warnings.warn(
                "genome.output_transform is not None but sympy_output_transform is None!"
            )

        input_idx = self.get_input_idx()
        output_idx = self.get_output_idx()
        order = network["topo_order"]

        hidden_idx = [
            i for i in network["nodes"] if i not in input_idx and i not in output_idx
        ]
        symbols = {}
        for i in network["nodes"]:
            if i in input_idx:
                symbols[-i - 1] = sp.Symbol(f"i{i - min(input_idx)}")  # origin_i
                symbols[i] = sp.Symbol(f"norm{i - min(input_idx)}")
            elif i in output_idx:
                symbols[i] = sp.Symbol(f"o{i - min(output_idx)}")
            else:  # hidden
                symbols[i] = sp.Symbol(f"h{i - min(hidden_idx)}")

        nodes_exprs = {}
        args_symbols = {}
        for i in order:

            if i in input_idx:
                nodes_exprs[symbols[-i - 1]] = symbols[
                    -i - 1
                ]  # origin equal to its symbol
                nodes_exprs[symbols[i]] = sympy_input_transform[i - min(input_idx)](
                    symbols[-i - 1]
                )  # normed i

            else:
                in_conns = [c for c in network["conns"] if c[1] == i]
                node_inputs = []
                for conn in in_conns:
                    val_represent = symbols[conn[0]]
                    # a_s -> args_symbols
                    val, a_s = self.conn_gene.sympy_func(
                        state,
                        network["conns"][conn],
                        val_represent,
                    )
                    args_symbols.update(a_s)
                    node_inputs.append(val)
                nodes_exprs[symbols[i]], a_s = self.node_gene.sympy_func(
                    state,
                    network["nodes"][i],
                    node_inputs,
                    is_output_node=(i in output_idx),
                )
                args_symbols.update(a_s)

                if i in output_idx and sympy_output_transform is not None:
                    nodes_exprs[symbols[i]] = sympy_output_transform(
                        nodes_exprs[symbols[i]]
                    )

        input_symbols = [symbols[-i - 1] for i in input_idx]
        reduced_exprs = nodes_exprs.copy()
        for i in order:
            reduced_exprs[symbols[i]] = reduced_exprs[symbols[i]].subs(reduced_exprs)

        output_exprs = [reduced_exprs[symbols[i]] for i in output_idx]

        lambdify_output_funcs = [
            sp.lambdify(
                input_symbols + list(args_symbols.keys()),
                exprs,
                modules=[backend, AGG.sympy_module(backend), ACT.sympy_module(backend)],
            )
            for exprs in output_exprs
        ]

        fixed_args_output_funcs = []
        for i in range(len(output_idx)):

            def f(inputs, i=i):
                return lambdify_output_funcs[i](*inputs, *args_symbols.values())

            fixed_args_output_funcs.append(f)

        forward_func = lambda inputs: jnp.array(
            [f(inputs) for f in fixed_args_output_funcs]
        )

        return (
            symbols,
            args_symbols,
            input_symbols,
            nodes_exprs,
            output_exprs,
            forward_func,
            network["topo_order"],
            network["useful_nodes"]
        )

    def visualize(
        self,
        network,
        rotate=0,
        reverse_node_order=False,
        size=(300, 300, 300),
        color=("yellow", "white", "blue"),
        with_labels=False,
        edgecolors="k",
        arrowstyle="->",
        arrowsize=3,
        edge_color=(0.3, 0.3, 0.3),
        save_path="network.svg",
        save_dpi=800,
        **kwargs,
    ):
        import networkx as nx
        from matplotlib import pyplot as plt

        conns_list = list(network["conns"])
        input_idx = self.get_input_idx()
        output_idx = self.get_output_idx()

        topo_order, topo_layers = network["topo_order"], network["topo_layers"]
        node2layer = {
            node: layer for layer, nodes in enumerate(topo_layers) for node in nodes
        }

        # reorder nodes in each layer to make them more compact
        subset_key = {}
        for layer, nodes in enumerate(topo_layers):
            if layer == 0 or len(nodes) == 1:
                subset_key[layer] = nodes
                continue
            nodes_y = []
            for node in nodes:
                node_y = 0
                for y, last_node in enumerate(topo_layers[layer-1]):
                    if (last_node, node) in conns_list:
                        node_y += y
                nodes_y.append(node_y)
            nodes = [node for _, node in sorted(zip(nodes_y, nodes))]
            subset_key[layer] = nodes

        if reverse_node_order:
            for layer, nodes in subset_key.items():
                subset_key[layer] = nodes[::-1]

        G = nx.DiGraph()

        if not isinstance(size, tuple):
            size = (size, size, size)
        if not isinstance(color, tuple):
            color = (color, color, color)

        for node in topo_order:
            if node in input_idx:
                G.add_node(node, subset=node2layer[node], size=size[0], color=color[0])
            elif node in output_idx:
                G.add_node(node, subset=node2layer[node], size=size[2], color=color[2])
            else:
                G.add_node(node, subset=node2layer[node], size=size[1], color=color[1])

        for conn in conns_list:
            G.add_edge(conn[0], conn[1])
        pos = nx.multipartite_layout(G, subset_key=subset_key)

        # if layout == "spring":
        #     pos = nx.spring_layout(G, pos = pos, fixed=input_idx + output_idx, weight=None)
        # elif layout == "spectral":
        #     pos = nx.spectral_layout(G, weight=None)

        def rotate_layout(pos, angle):
            angle_rad = np.deg2rad(angle)
            cos_angle, sin_angle = np.cos(angle_rad), np.sin(angle_rad)
            rotated_pos = {}
            for node, (x, y) in pos.items():
                rotated_pos[node] = (
                    cos_angle * x - sin_angle * y,
                    sin_angle * x + cos_angle * y,
                )
            return rotated_pos

        rotated_pos = rotate_layout(pos, rotate)

        node_sizes = [n["size"] for n in G.nodes.values()]
        node_colors = [n["color"] for n in G.nodes.values()]

        # for layer, nodes in enumerate(topo_layers):
        #     if layer < 2 or len(nodes) == 0:
        #         continue
        #     arc_edges_posi, arc_edges_nega = [], []
        #     for node in nodes:
        #         for input_node in input_idx:
        #             if (input_node, node) not in conns_list:
        #                 continue
        #             relative_pos = pos[input_node] - pos[node]
        #             relative_pos = relative_pos[0] * relative_pos[1]
        #             if relative_pos > 0:
        #                 arc_edges_posi.append((input_node, node))
        #             else:
        #                 arc_edges_nega.append((input_node, node))
        #     if len(arc_edges_posi) > 0:
        #         nx.draw_networkx_edges(
        #             G,
        #             pos=rotated_pos,
        #             edgelist=arc_edges_posi,
        #             arrowstyle=arrowstyle,
        #             arrowsize=arrowsize,
        #             edge_color=edge_color,
        #             connectionstyle="arc3,rad=0.5"
        #         )
        #         G.remove_edges_from(arc_edges_posi)
        #     if len(arc_edges_nega) > 0:
        #         nx.draw_networkx_edges(
        #             G,
        #             pos=rotated_pos,
        #             edgelist=arc_edges_nega,
        #             arrowstyle=arrowstyle,
        #             arrowsize=arrowsize,
        #             edge_color=edge_color,
        #             connectionstyle="arc3,rad=-0.5"
        #         )
        #         G.remove_edges_from(arc_edges_nega)

        nx.draw(
            G,
            pos=rotated_pos,
            node_size=node_sizes,
            node_color=node_colors,
            with_labels=with_labels,
            edgecolors=edgecolors,
            arrowstyle=arrowstyle,
            arrowsize=arrowsize,
            edge_color=edge_color
        )
        plt.savefig(save_path, dpi=save_dpi)
        plt.close()
