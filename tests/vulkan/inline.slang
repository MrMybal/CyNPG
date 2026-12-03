// SPDX-License-Identifier: MIT
import cynpg;
import cynnl;
struct PC{uint count;uint lobes;float kmax;uint pad;};
[[vk::push_constant]] ConstantBuffer<PC> pc;
[[vk::binding(0,0)]] StructuredBuffer<CynnlInlineEvalDesc> desc;
[[vk::binding(1,0)]] StructuredBuffer<CynnlEncodingSliceDesc> slices;
[[vk::binding(2,0)]] StructuredBuffer<CynnlGridLevelDesc> levels;
[[vk::binding(3,0)]] ByteAddressBuffer encHalf;
[[vk::binding(4,0)]] StructuredBuffer<CynnlLayerDesc> layers;
[[vk::binding(5,0)]] ByteAddressBuffer weightsHalf;
[[vk::binding(6,0)]] StructuredBuffer<float> features;
[[vk::binding(7,0)]] RWStructuredBuffer<CynpgLobe> output;
[shader("compute")][numthreads(64,1,1)]
void InlineParity(uint3 gid:SV_GroupID,uint3 gtid:SV_GroupThreadID){
    uint i=cynnlLinearThreadIndex(gid,gtid,64);if(i>=pc.count)return;CynnlInlineEvalDesc d=desc[0];
    float x[CYNNL_MAX_HIDDEN];for(uint j=0;j<CYNNL_MAX_HIDDEN;++j)x[j]=j<d.inputDim?features[i*d.inputDim+j]:0;
    CynpgMixture m=cynpgQueryInlineFp16(d,pc.lobes,pc.kmax,x,slices,levels,encHalf,layers,weightsHalf);
    for(uint k=0;k<pc.lobes;++k)output[i*pc.lobes+k]=m.lobes[k];
}
