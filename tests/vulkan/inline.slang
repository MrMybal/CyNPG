// SPDX-License-Identifier: MIT
import cynpg;
import cynnl;
struct PC{uint count;uint inputDim;uint sliceCount;uint encodedDim;uint layers;uint lobes;float kmax;uint pad;};
[[vk::push_constant]] ConstantBuffer<PC> pc;
[[vk::binding(0,0)]] StructuredBuffer<CynnlEncodingSliceDesc> slices;
[[vk::binding(1,0)]] StructuredBuffer<CynnlGridLevelDesc> levels;
[[vk::binding(2,0)]] ByteAddressBuffer encHalf;
[[vk::binding(3,0)]] StructuredBuffer<CynnlLayerDesc> layers;
[[vk::binding(4,0)]] ByteAddressBuffer weightsHalf;
[[vk::binding(5,0)]] StructuredBuffer<float> features;
[[vk::binding(6,0)]] RWStructuredBuffer<CynpgLobe> output;
[shader("compute")][numthreads(64,1,1)]
void InlineParity(uint3 tid:SV_DispatchThreadID){uint i=tid.x;if(i>=pc.count)return;float x[CYNNL_MAX_HIDDEN];for(uint j=0;j<pc.inputDim;++j)x[j]=features[i*pc.inputDim+j];CynpgMixture m=cynpgQueryInlineFp16(x,pc.sliceCount,pc.encodedDim,pc.layers,pc.lobes,pc.kmax,slices,levels,encHalf,layers,weightsHalf);for(uint k=0;k<pc.lobes;++k)output[i*pc.lobes+k]=m.lobes[k];}
