namespace FunAsrNet.Vulkan;

/// <summary>八条 GPU 通道分别计算连续 Q8_0 块，再按原块顺序累加，减少子组交换。</summary>
internal static partial class CooperativeQuantizedShader
{
    /// <summary>需要完整子组和 shuffle 支持；边界行仍参与交换，只有有效行写回。</summary>
    internal const string Source = """
        #version 450
        #extension GL_KHR_shader_subgroup_basic : require
        #extension GL_KHR_shader_subgroup_shuffle : require
        #ifdef INTEGER_DOT
        #extension GL_EXT_integer_dot_product : require
        #endif
        layout(local_size_x=128) in;
        layout(set=0,binding=0) readonly buffer Input { uvec4 xq[]; };
        layout(set=0,binding=1) readonly buffer Weight { uvec4 wq[]; };
        layout(set=0,binding=2) readonly buffer InputScale { float xs[]; };
        layout(set=0,binding=3) readonly buffer WeightScale { float ws[]; };
        layout(set=0,binding=4) readonly buffer Bias { float bias[]; };
        layout(set=0,binding=5) writeonly buffer Output { float y[]; };
        layout(push_constant) uniform Parameters { uint M; uint N; uint K; uint hasBias; } p;
        int byteAt(uint value,uint at) { return int(value << (24-at*8)) >> 24; }
        int dot16(uvec4 a,uvec4 b) {
        #ifdef INTEGER_DOT
            return dotPacked4x8EXT(int(a.x),int(b.x))+dotPacked4x8EXT(int(a.y),int(b.y))
                 + dotPacked4x8EXT(int(a.z),int(b.z))+dotPacked4x8EXT(int(a.w),int(b.w));
        #else
            int total=0;
            for(uint i=0;i<4;i++)
                for(uint j=0;j<4;j++) total+=byteAt(a[i],j)*byteAt(b[i],j);
            return total;
        #endif
        }
        void main() {
            uint row=gl_WorkGroupID.x*16+gl_SubgroupID*(gl_SubgroupSize/8)+gl_SubgroupInvocationID/8;
            uint frame=gl_WorkGroupID.y, word=gl_SubgroupInvocationID&7;
            bool valid=row<p.N && frame<p.M;
            precise float total=0.0;
            uint blocks=p.K/32;
            for(uint first=0;first<blocks;first+=8) {
                uint block=first+word;
                int sum=0;
                if(valid && block<blocks) {
                    uint x=(frame*blocks+block)*2, w=(row*blocks+block)*2;
                    sum=dot16(xq[x],wq[w])+dot16(xq[x+1],wq[w+1]);
                }
                precise float product=0.0;
                if(valid && block<blocks) {
                    if((p.hasBias&2)!=0) {
                        precise float scale=ws[row*blocks+block]*xs[frame*blocks+block];
                        product=float(sum)*scale;
                    } else {
                        precise float scaled=float(sum)*ws[row*blocks+block];
                        product=scaled*xs[frame*blocks+block];
                    }
                }
                for(uint offset=0;offset<min(8,blocks-first);offset++) {
                    float term=subgroupShuffle(product,(gl_SubgroupInvocationID&~7u)+offset);
                    if(word==0) total=total+term;
                }
            }
            if(valid && word==0) y[frame*p.N+row]=total+((p.hasBias&1)!=0 ? bias[row] : 0.0);
        }
        """;
}
