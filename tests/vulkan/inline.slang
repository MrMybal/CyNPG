// SPDX-License-Identifier: MIT
// Inline parity in four variants (tests/vulkan/programs.inc): bound buffers or device addresses,
// FP16 module (cynpg) or CoopVec module (cynpg_coopvec, CYNPG_TEST_COOPVEC). One body for all of them:
// the interface a host shader sees is the same in both modules. Compiled with -fvk-use-scalar-layout,
// like Cyveyl's host shaders.
import cynnl;
#if defined(CYNPG_TEST_COOPVEC)
import cynpg_coopvec;
#else
import cynpg;
#endif
struct PC{uint count;uint lobes;float kmax;uint pad;uint2 guide;};
[[vk::push_constant]] ConstantBuffer<PC> pc;
[[vk::binding(0,0)]] StructuredBuffer<CynnlInlineEvalDesc> desc;
[[vk::binding(1,0)]] StructuredBuffer<CynnlEncodingSliceDesc> slices;
[[vk::binding(2,0)]] StructuredBuffer<CynnlGridLevelDesc> levels;
[[vk::binding(3,0)]] ByteAddressBuffer encHalf;
[[vk::binding(4,0)]] StructuredBuffer<CynnlLayerDesc> layers;
[[vk::binding(5,0)]] ByteAddressBuffer mlpHalf;
[[vk::binding(6,0)]] StructuredBuffer<CynnlCoopLayerMeta> coopLayers;
[[vk::binding(7,0)]] ByteAddressBuffer coopWeights;
[[vk::binding(8,0)]] ByteAddressBuffer coopBiases;
[[vk::binding(9,0)]] StructuredBuffer<float> features;
[[vk::binding(10,0)]] RWStructuredBuffer<CynpgLobe> output;
[[vk::binding(11,0)]] StructuredBuffer<CynpgQuery> queries;
void store(uint i,CynpgMixture m){for(uint k=0;k<pc.lobes;++k)output[i*pc.lobes+k]=m.lobes[k];}
// Encoded inputs (encodeQuery on the CPU) and the network buffers of VkNpgSession::inlineBindings().
[shader("compute")][numthreads(64,1,1)]
void InlineBuffers(uint3 gid:SV_GroupID,uint3 gtid:SV_GroupThreadID){
    uint i=cynnlLinearThreadIndex(gid,gtid,64);if(i>=pc.count)return;CynnlInlineEvalDesc d=desc[0];
    float x[CYNNL_MAX_HIDDEN];for(uint j=0;j<CYNNL_MAX_HIDDEN;++j)x[j]=j<d.inputDim?features[i*d.inputDim+j]:0;
    CynnlInlineBuffers net;
    net.encodingSlices=slices;net.gridLevels=levels;net.encodingParamsFp16=encHalf;net.mlpLayers=layers;
    net.mlpFp16=mlpHalf;net.coopLayers=coopLayers;net.coopWeights=coopWeights;net.coopBiases=coopBiases;
    store(i,cynpgQueryInline(d,pc.lobes,pc.kmax,x,net));
}
// Raw queries and nothing but the device address of the session's InlineGuide (Cyveyl's hostData).
[shader("compute")][numthreads(64,1,1)]
void InlineAddresses(uint3 gid:SV_GroupID,uint3 gtid:SV_GroupThreadID){
    uint i=cynnlLinearThreadIndex(gid,gtid,64);if(i>=pc.count)return;
    CynpgInlineGuide g=cynpgLoadInlineGuide(uint64_t(pc.guide.x)|(uint64_t(pc.guide.y)<<32));
    CynpgQuery q=queries[i];
    store(i,cynpgGuideInline(g,q.position,q.normal));
}
