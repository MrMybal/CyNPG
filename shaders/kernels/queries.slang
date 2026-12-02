// SPDX-License-Identifier: MIT
import cynpg;
struct QueryPC {uint capacity;uint indirect;uint inputDim;uint outputDim;uint lobeCount;uint training;float kmax;uint pad;float3 lower;float pad1;float3 upper;float pad2;};
[[vk::push_constant]] ConstantBuffer<QueryPC> pc;
[[vk::binding(0,0)]] ByteAddressBuffer source;
[[vk::binding(1,0)]] RWStructuredBuffer<float> features;
[[vk::binding(2,0)]] StructuredBuffer<uint> countIn;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> countOut;
[[vk::binding(4,0)]] StructuredBuffer<float> predictions;
[[vk::binding(5,0)]] RWStructuredBuffer<CynpgLobe> lobes;
[shader("compute")][numthreads(64,1,1)]
void PrepareGuideQueries(uint3 tid:SV_DispatchThreadID) {
    uint n=pc.indirect!=0?min(countIn[0],pc.capacity):pc.capacity;
    uint i=tid.x;if(i==0) countOut[0]=n;if(i>=pc.capacity)return;
    // Zero unused training features, so direct recordEncode of a capacity-sized
    // batch never reads undefined scratch when the GPU counter is small/zero.
    uint base=i*pc.inputDim;
    if(i>=n){for(uint j=0;j<pc.inputDim;++j)features[base+j]=0;return;}
    uint off=i*(pc.training!=0?64:32);float3 p=asfloat(source.Load3(off));float3 norm=asfloat(source.Load3(off+16));
    p=all(isfinite(p))?saturate((p-pc.lower)/(pc.upper-pc.lower)):float3(.5);
    features[base]=p.x;features[base+1]=p.y;features[base+2]=p.z;
    if(pc.inputDim==6){norm=cynpgNormalize(norm);features[base+3]=norm.x;features[base+4]=norm.y;features[base+5]=norm.z;}
}
[shader("compute")][numthreads(64,1,1)]
void UnpackVmfLobes(uint3 tid:SV_DispatchThreadID) {
    uint i=tid.x;if(i>=countOut[0])return;float raw[48];
    for(uint j=0;j<pc.outputDim;++j)raw[j]=predictions[i*pc.outputDim+j];
    CynpgMixture m=cynpgDecodeVmf(raw,pc.lobeCount,pc.kmax);for(uint k=0;k<pc.lobeCount;++k)lobes[i*pc.lobeCount+k]=m.lobes[k];
}
