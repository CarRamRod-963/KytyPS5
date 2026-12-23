#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

uint32_t MeshArray(EmitterState& state, spv::StorageClass storage, uint32_t type, uint32_t count) {
	const auto array = state.builder.Type(spv::OpTypeArray, type, ConstantU32(state, count));
	return state.builder.DefineGlobalVariable(TypePointer(state, storage, array), storage);
}

uint32_t MeshElement(EmitterState& state, uint32_t variable, spv::StorageClass storage,
                     uint32_t type, uint32_t index) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, storage, type), pointer,
	                          variable, index);
	return pointer;
}

uint32_t MeshLoad(EmitterState& state, uint32_t variable, spv::StorageClass storage, uint32_t type,
                  uint32_t index) {
	const auto pointer = MeshElement(state, variable, storage, type, index);
	const auto value   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, type, value, pointer);
	return value;
}

uint32_t MeshOutputType(EmitterState& state, IR::StageOutputKind kind) {
	switch (kind) {
		case IR::StageOutputKind::Layer: return TypeU32(state);
		case IR::StageOutputKind::ClipDistance:
		case IR::StageOutputKind::CullDistance: return TypeF32(state);
		case IR::StageOutputKind::Position:
		case IR::StageOutputKind::Parameter: return TypeF32Vector(state, 4);
		default: EXIT("unsupported mesh output kind=%u\n", static_cast<uint32_t>(kind));
	}
}

uint32_t MeshBool(EmitterState& state, spv::Op op, uint32_t a, uint32_t b) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(op, TypeBool(state), result, a, b);
	return result;
}

uint32_t MeshSelectU32(EmitterState& state, uint32_t condition, uint32_t accept, uint32_t reject) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelect, TypeU32(state), result, condition, accept, reject);
	return result;
}

uint32_t MeshPrimitiveType(EmitterState& state) {
	const auto size = state.input_info.vertex->mesh.output_primitive_size;
	return size == 1u ? TypeU32(state) : TypeU32Vector(state, size);
}

} // namespace

void DefineMeshOutputs(EmitterState& state, uint32_t clip_distance_count,
                       uint32_t cull_distance_count) {
	const auto& mesh = state.input_info.vertex->mesh;
	for (auto& output: state.outputs) {
		const auto type = MeshOutputType(state, output.kind);
		const bool clip = output.kind == IR::StageOutputKind::ClipDistance;
		const bool cull = output.kind == IR::StageOutputKind::CullDistance;
		auto& variable = clip ? state.clip_distance_variable
		                 : cull ? state.cull_distance_variable : output.variable_id;
		const bool layer_block =
		    output.kind == IR::StageOutputKind::Layer && state.profile.mesh_layer_in_block;
		if (variable == 0 && layer_block) {
			// AMD's compiler takes a per-primitive Layer only as a block member (Profile).
			const auto block = state.builder.DecoratedType(
			    spv::OpTypeStruct,
			    {{spv::OpDecorate, {spv::DecorationBlock}},
			     {spv::OpMemberDecorate, {0, spv::DecorationBuiltIn, spv::BuiltInLayer}},
			     {spv::OpMemberDecorate, {0, spv::DecorationPerPrimitiveEXT}}},
			    type);
			variable = MeshArray(state, spv::StorageClassOutput, block, mesh.max_primitives);
			state.interface_variables.push_back(variable);
			state.builder.AddName(variable, output.debug_name.c_str());
		} else if (variable == 0) {
			const auto element_type = clip || cull
			                              ? state.builder.Type(spv::OpTypeArray, type,
			                                                   ConstantU32(state, clip ? clip_distance_count
			                                                                           : cull_distance_count))
			                              : type;
			variable = MeshArray(state, spv::StorageClassOutput, element_type,
			                     output.kind == IR::StageOutputKind::Layer ? mesh.max_primitives
			                                                             : mesh.max_vertices);
			state.interface_variables.push_back(variable);
			state.builder.AddName(variable, output.debug_name.c_str());
			if (output.kind == IR::StageOutputKind::Parameter) {
				state.builder.AddAnnotation(spv::OpDecorate, variable,
				                            spv::DecorationLocation, output.location);
			} else {
				const auto builtin = clip ? spv::BuiltInClipDistance
				                     : cull ? spv::BuiltInCullDistance
				                     : output.kind == IR::StageOutputKind::Layer ? spv::BuiltInLayer
				                                                                 : spv::BuiltInPosition;
				state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationBuiltIn, builtin);
				if (builtin == spv::BuiltInPosition) {
					state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationInvariant);
				}
			}
			if (output.kind == IR::StageOutputKind::Layer) {
				state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationPerPrimitiveEXT);
			}
		}
		output.variable_id = variable;
		// Only Layer is read by another invocation, through the primitive's provoking vertex.
		const bool shared = output.kind == IR::StageOutputKind::Layer;
		output.mesh_data_variable =
		    MeshArray(state, shared ? spv::StorageClassWorkgroup : spv::StorageClassPrivate, type,
		              shared ? mesh.max_vertices : state.lane_count);
	}
	state.mesh_allocation = MeshArray(state, spv::StorageClassWorkgroup, TypeU32(state), 2);
	state.mesh_primitive_data[0] =
	    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
	state.mesh_primitives = MeshArray(state, spv::StorageClassOutput, MeshPrimitiveType(state),
	                                  mesh.max_primitives);
	const auto per_primitive = [&](uint32_t type, spv::BuiltIn builtin) {
		const auto variable = MeshArray(state, spv::StorageClassOutput, type, mesh.max_primitives);
		state.interface_variables.push_back(variable);
		state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationBuiltIn, builtin);
		state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationPerPrimitiveEXT);
		return variable;
	};
	state.mesh_cull = per_primitive(TypeBool(state), spv::BuiltInCullPrimitiveEXT);
	if (mesh.output_primitive_id) {
		state.mesh_primitive_data[1] =
		    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
		state.mesh_primitive_id = per_primitive(TypeI32(state), spv::BuiltInPrimitiveId);
	}
	state.interface_variables.push_back(state.mesh_primitives);
	constexpr spv::BuiltIn indices[] = {spv::BuiltInPrimitivePointIndicesEXT,
	                                    spv::BuiltInPrimitiveLineIndicesEXT,
	                                    spv::BuiltInPrimitiveTriangleIndicesEXT};
	state.builder.AddAnnotation(spv::OpDecorate, state.mesh_primitives, spv::DecorationBuiltIn,
	                            indices[mesh.output_primitive_size - 1u]);
}

uint32_t MeshOutputPointer(EmitterState& state, IR::StageOutputKind kind, uint32_t index) {
	const auto output = std::ranges::find_if(state.outputs, [=](const OutputBinding& binding) {
		return binding.kind == kind && binding.index == index;
	});
	if (output == state.outputs.end()) {
		EXIT("mesh export has no output binding: kind=%u index=%u\n", static_cast<uint32_t>(kind),
		     index);
	}
	const bool shared = kind == IR::StageOutputKind::Layer;
	return MeshElement(
	    state, output->mesh_data_variable,
	    shared ? spv::StorageClassWorkgroup : spv::StorageClassPrivate, MeshOutputType(state, kind),
	    shared ? EmitLocalInvocationIndex(state) : ConstantU32(state, state.lane_half));
}

uint32_t MeshPrimitivePointer(EmitterState& state, uint32_t component) {
	return MeshElement(state, state.mesh_primitive_data[component], spv::StorageClassPrivate, TypeU32(state),
	                   ConstantU32(state, state.lane_half));
}

void EmitMeshAllocate(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto first = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), first,
	                          EmitLocalInvocationIndex(state), ConstantU32(state, 0));
	EmitIfCondition(state, first, [&] {
		const auto allocation = ctx.Arg(inst, 0);
		for (uint32_t field = 0; field < 2; field++) {
			const auto value = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpBitFieldUExtract, TypeU32(state), value, allocation,
			                          ConstantU32(state, field * 12u),
			                          ConstantU32(state, field == 0 ? 10u : 11u));
			const auto pointer =
			    MeshElement(state, state.mesh_allocation, spv::StorageClassWorkgroup,
			                TypeU32(state), ConstantU32(state, field));
			state.builder.AddFunction(spv::OpStore, pointer, value);
		}
	});
}

uint32_t EmitMeshTaskParameter(EmitterState& state, uint32_t index) {
	if (index == IR::PushData::MeshTaskGroupIndexDword) {
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, state.mesh_group_index);
		return value;
	}
	return MeshLoad(state, state.mesh_payload, spv::StorageClassTaskPayloadWorkgroupEXT,
	                TypeU32(state), ConstantU32(state, index));
}

void EmitMeshEntryPoint(EmitterState& state) {
	state.builder.AddFunction(spv::OpFunction, TypeVoid(state), state.main_func,
	                          spv::FunctionControlMaskNone, TypeFunction(state));
	EmitLabel(state, state.builder.AllocateId());
	const auto& mesh     = state.input_info.vertex->mesh;
	const bool  at_entry = state.profile.mesh_outputs_at_entry;
	uint32_t    window   = 0;
	if (state.profile.mesh_layer_windows &&
	    std::ranges::any_of(state.outputs, [](const OutputBinding& output) {
		    return output.kind == IR::StageOutputKind::Layer;
	    })) {
		window = EmitPushDataLoad(state, ConstantU32(state, IR::PushData::MeshLayerWindowDword));
	}
	if (at_entry) {
		// The declared maxima are allocated before the guest program runs (Profile); primitives the
		// guest does not allocate are culled below. Its own allocation starts empty, in case it
		// makes none.
		state.builder.AddFunction(spv::OpSetMeshOutputsEXT, ConstantU32(state, mesh.max_vertices),
		                          ConstantU32(state, mesh.max_primitives));
		state.lane_half = 0;
		const auto first =
		    MeshBool(state, spv::OpIEqual, EmitLocalInvocationIndex(state), ConstantU32(state, 0));
		EmitIfCondition(state, first, [&] {
			for (uint32_t field = 0; field < 2; field++) {
				state.builder.AddFunction(spv::OpStore,
				                          MeshElement(state, state.mesh_allocation,
				                                      spv::StorageClassWorkgroup, TypeU32(state),
				                                      ConstantU32(state, field)),
				                          ConstantU32(state, 0));
			}
		});
		EmitBarrier(state);
	}
	auto launched = ConstantBool(state, true);
	if (state.mesh_payload != 0) {
		const auto column     = EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, 0);
		const auto row        = EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, 1);
		const auto row_groups = EmitMeshTaskParameter(state, IR::PushData::MeshTaskRowGroupsDword);
		const auto index =
		    EmitAddU32(state, EmitBinaryU32(state, spv::OpIMul, row, row_groups), column);
		state.builder.AddFunction(spv::OpStore, state.mesh_group_index, index);
		launched = Binary(state, spv::OpULessThan, TypeBool(state), index,
		                  EmitMeshTaskParameter(state, IR::PushData::MeshTaskGroupCountDword));
	}
	EmitIfCondition(state, launched, [&] {
		state.builder.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.builder.AllocateId(),
		                          state.mesh_guest_func);
	});
	// All guest waves finish before the uniform Vulkan allocation and output stores.
	EmitBarrier(state);
	auto vertices   = MeshLoad(state, state.mesh_allocation, spv::StorageClassWorkgroup,
	                           TypeU32(state), ConstantU32(state, 0));
	auto primitives = MeshLoad(state, state.mesh_allocation, spv::StorageClassWorkgroup,
	                           TypeU32(state), ConstantU32(state, 1));
	if (at_entry) {
		// An allocation past the declared maxima outputs nothing.
		const auto valid = MeshBool(
		    state, spv::OpLogicalAnd,
		    MeshBool(state, spv::OpULessThanEqual, vertices, ConstantU32(state, mesh.max_vertices)),
		    MeshBool(state, spv::OpULessThanEqual, primitives,
		             ConstantU32(state, mesh.max_primitives)));
		vertices   = MeshSelectU32(state, valid, vertices, ConstantU32(state, 0));
		primitives = MeshSelectU32(state, valid, primitives, ConstantU32(state, 0));
	} else {
		// A cell behind the last group ran no guest program, so its allocation holds nothing.
		if (state.mesh_payload != 0) {
			vertices   = Select(state, TypeU32(state), launched, vertices, ConstantU32(state, 0));
			primitives = Select(state, TypeU32(state), launched, primitives, ConstantU32(state, 0));
		}
		state.builder.AddFunction(spv::OpSetMeshOutputsEXT, vertices,
		                          primitives); // OpSetMeshOutputsEXT
	}
	for (uint32_t half = 0; half < state.lane_count; half++) {
		state.lane_half      = half;
		const auto index     = EmitLocalInvocationIndex(state);
		const auto is_vertex = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpULessThan, TypeBool(state), is_vertex, index, vertices);
		EmitIfCondition(state, is_vertex, [&] {
			for (const auto& output: state.outputs) {
				if (output.kind == IR::StageOutputKind::Layer) {
					continue;
				}
				const auto type  = MeshOutputType(state, output.kind);
				const auto value =
				    MeshLoad(state, output.mesh_data_variable, spv::StorageClassPrivate, type,
				             ConstantU32(state, half));
				uint32_t pointer;
				if (output.kind == IR::StageOutputKind::ClipDistance ||
				    output.kind == IR::StageOutputKind::CullDistance) {
					pointer = state.builder.AllocateId();
					state.builder.AddFunction(
					    spv::OpAccessChain, TypePointer(state, spv::StorageClassOutput, type), pointer,
					    output.variable_id, index, ConstantU32(state, output.index));
				} else {
					pointer = MeshElement(state, output.variable_id, spv::StorageClassOutput, type, index);
				}
				state.builder.AddFunction(spv::OpStore, pointer, value);
			}
		});
		const auto is_primitive = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpULessThan, TypeBool(state), is_primitive, index,
		                          at_entry ? ConstantU32(state, mesh.max_primitives) : primitives);
		EmitIfCondition(state, is_primitive, [&] {
			const auto packed = MeshLoad(state, state.mesh_primitive_data[0], spv::StorageClassPrivate,
			                             TypeU32(state), ConstantU32(state, half));
			const auto size = state.input_info.vertex->mesh.output_primitive_size;
			const auto type = MeshPrimitiveType(state);
			uint32_t   vertex[3] {};
			for (uint32_t component = 0; component < size; component++) {
				vertex[component] = state.builder.AllocateId();
				state.builder.AddFunction(
				    spv::OpBitFieldUExtract, TypeU32(state), vertex[component], packed,
				    ConstantU32(state, component * 10u), ConstantU32(state, 9));
			}
			const auto null_culled = [&] {
				const auto null_bit = EmitBinaryU32(state, spv::OpBitwiseAnd, packed,
				                                    ConstantU32(state, 0x80000000u));
				const auto culled   = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpINotEqual, TypeBool(state), culled, null_bit,
				                          ConstantU32(state, 0));
				return culled;
			};
			uint32_t culled = 0;
			if (at_entry) {
				// Primitives past the guest's allocation, or naming a vertex past it, are culled
				// and name vertex 0.
				culled = MeshBool(state, spv::OpLogicalOr, null_culled(),
				                  MeshBool(state, spv::OpUGreaterThanEqual, index, primitives));
				for (uint32_t component = 0; component < size; component++) {
					culled = MeshBool(
					    state, spv::OpLogicalOr, culled,
					    MeshBool(state, spv::OpUGreaterThanEqual, vertex[component], vertices));
				}
				for (uint32_t component = 0; component < size; component++) {
					vertex[component] =
					    MeshSelectU32(state, culled, ConstantU32(state, 0), vertex[component]);
				}
			}
			auto primitive = vertex[0];
			if (size > 1u) {
				primitive = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpCompositeConstruct, type, primitive,
				                          std::span<const uint32_t>(vertex, size));
			}
			state.builder.AddFunction(
			    spv::OpStore,
			    MeshElement(state, state.mesh_primitives, spv::StorageClassOutput, type, index),
			    primitive);
			if (state.mesh_primitive_id) {
				const auto payload = MeshLoad(state, state.mesh_primitive_data[1], spv::StorageClassPrivate,
				                              TypeU32(state), ConstantU32(state, half));
				const auto id = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitcast, TypeI32(state), id, payload);
				state.builder.AddFunction(spv::OpStore,
				                          MeshElement(state, state.mesh_primitive_id, spv::StorageClassOutput,
				                                      TypeI32(state), index), id);
			}
			if (!at_entry) {
				culled = null_culled();
			}
			state.builder.AddFunction(spv::OpStore,
			                          MeshElement(state, state.mesh_cull, spv::StorageClassOutput,
			                                      TypeBool(state), index),
			                          culled);
			for (const auto& output: state.outputs) {
				if (output.kind != IR::StageOutputKind::Layer) {
					continue;
				}
				const auto layer = MeshLoad(state, output.mesh_data_variable,
				                            spv::StorageClassWorkgroup, TypeU32(state),
				                            vertex[state.input_info.vertex->mesh.provoking_vertex]);
				if (window != 0) {
					// Window k draws only the primitives of layers 8k..8k+7. The driver keeps
					// Layer & 7 for the attachment views of the window and gives the pixel stage
					// the whole value; no window (UINT32_MAX) draws every primitive.
					const auto windowed =
					    MeshBool(state, spv::OpINotEqual, window, ConstantU32(state, UINT32_MAX));
					const auto other =
					    MeshBool(state, spv::OpLogicalAnd, windowed,
					             MeshBool(state, spv::OpINotEqual,
					                      EmitBinaryU32(state, spv::OpShiftRightLogical, layer,
					                                    ConstantU32(state, 3)),
					                      window));
					state.builder.AddFunction(spv::OpStore,
					                          MeshElement(state, state.mesh_cull,
					                                      spv::StorageClassOutput, TypeBool(state),
					                                      index),
					                          MeshBool(state, spv::OpLogicalOr, culled, other));
				}
				uint32_t pointer = 0;
				if (state.profile.mesh_layer_in_block) {
					pointer = state.builder.AllocateId();
					state.builder.AddFunction(
					    spv::OpAccessChain,
					    TypePointer(state, spv::StorageClassOutput, TypeU32(state)), pointer,
					    output.variable_id, index, ConstantU32(state, 0));
				} else {
					pointer = MeshElement(state, output.variable_id, spv::StorageClassOutput,
					                      TypeU32(state), index);
				}
				state.builder.AddFunction(spv::OpStore, pointer, layer);
			}
		});
	}
	state.lane_half = 0;
	state.builder.AddFunction(spv::OpReturn);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
