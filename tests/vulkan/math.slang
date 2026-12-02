// SPDX-License-Identifier: MIT
import cynpg;
struct PC {uint count;uint lobes;uint dim;uint seed;};
[[vk::push_constant]] ConstantBuffer<PC> pc;
[[vk::binding(0,0)]] StructuredBuffer<float> raw;
[[vk::binding(1,0)]] StructuredBuffer<CynpgTrainingSample> samples;
[[vk::binding(2,0)]] RWStructuredBuffer<float> output;
[shader("compute")][numthreads(64,1,1)]
void MathParity(uint3 tid:SV_DispatchThreadID) {
    uint i=tid.x;if(i>=pc.count)return;float r[48],g[48];for(uint j=0;j<pc.dim;++j)r[j]=raw[i*pc.dim+j];
    CynpgMixture m=cynpgDecodeVmf(r,pc.lobes);CynpgTrainingSample t=samples[i];
    uint rng=pc.seed+i;CynpgDirectionSample s=cynpgSampleVmfMixture(m,rng);
    uint base=i*(pc.dim+6);output[base]=cynpgEvalVmfMixturePdf(m,t.direction);output[base+1]=s.direction.x;output[base+2]=s.direction.y;output[base+3]=s.direction.z;output[base+4]=s.pdf;
    float weight=cynpgTrainingWeight(t.incidentRadiance,t.generatingPdf,100);
    output[base+5]=cynpgComputeKlGradient(r,pc.lobes,t.direction,weight,1e-12,500,g);
    for(uint j=0;j<pc.dim;++j)output[base+6+j]=r[j]-.5*pc.dim*clamp(g[j],-10.0,10.0);
}
