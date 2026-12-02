// SPDX-License-Identifier: MIT
import cynpg;
struct KlPC {uint capacity;uint outputDim;uint lobeCount;uint stride;uint layerOffset;uint halfPredictions;float clip;float maxWeight;float kmax;float epsilon;uint pad0;uint pad1;};
[[vk::push_constant]] ConstantBuffer<KlPC> pc;
[[vk::binding(0,0)]] ByteAddressBuffer predictions;
[[vk::binding(1,0)]] StructuredBuffer<CynpgTrainingSample> samples;
[[vk::binding(2,0)]] RWStructuredBuffer<float> targets;
[[vk::binding(3,0)]] StructuredBuffer<uint> count;
[shader("compute")][numthreads(64,1,1)]
void ComputeKlPseudoTargets(uint3 tid:SV_DispatchThreadID) {
    uint i=tid.x;if(i>=min(count[0],pc.capacity))return;
    float raw[48],gradient[48];
    for(uint j=0;j<pc.outputDim;++j) {
        uint index=pc.layerOffset+i*pc.stride+j;
        raw[j]=pc.halfPredictions!=0?f16tof32((predictions.Load((index>>1)*4)>>((index&1)*16))&65535):asfloat(predictions.Load(index*4));
    }
    CynpgTrainingSample s=samples[i];
    float weight=cynpgTrainingWeight(s.incidentRadiance,s.generatingPdf,pc.maxWeight);
    if(!all(isfinite(s.direction))||abs(dot(s.direction,s.direction)-1)>1e-3) weight=0;
    cynpgComputeKlGradient(raw,pc.lobeCount,weight>0?s.direction:float3(0,0,1),weight,pc.epsilon,pc.kmax,gradient);
    for(uint j=0;j<pc.outputDim;++j) targets[i*pc.outputDim+j]=raw[j]-.5*pc.outputDim*clamp(gradient[j],-pc.clip,pc.clip);
}
