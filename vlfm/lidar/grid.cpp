// Sparse 8^3 blocks. Integer DDA visits the source cell up to the first return.
// Local axes are forward, left, up. A physical hit dominates a free traversal.
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdint>
using namespace std;
constexpr int N=2048, M=N*N;
struct Cell {uint16_t hit=0,pass=0;};
struct Block {Cell v[512];};
struct Grid {
 vector<Block*> page;
 vector<Cell> bev;
 vector<int> last,stamp;
 int clock=0;
 Grid():page(128*128*32,nullptr),bev(M),last(M,-1),stamp(M){}
 ~Grid(){for(auto p:page)delete p;}
 Cell* lookup(int x,int y,int z,bool write){
    auto& p=page[((x>>3)*128+(y>>3))*32+(z>>3)];
    if(!p && write)p=new Block();
    return p ? &p->v[(x%8)*64+(y%8)*8+z%8] : nullptr;
 }
};
inline void add(Cell& c,bool hit){
    auto& n=hit?c.hit:c.pass;
    if(n<65535)++n;
}
inline int state(Cell* c){return !c?0:c->hit?2:c->pass?1:0;}
inline int id2(int x,int y){return x*N+(N-y);}
inline bool inside2(int x,int y){return unsigned(x)<N && y>0 && y<=N;}
inline bool inside3(int x,int y,int z){return unsigned(x)<1024 && unsigned(y)<1024 && unsigned(z)<256;}
inline int id3(int x,int y,int z){return ((x*1024+y)<<8)+z;}
struct Axis{
    int i,end,s;double t,dt;
    Axis(double start,double stop){
        i=floor(start);end=floor(stop);
        double d=stop-start;
        s=d>0?1:-1;
        dt=d?1/abs(d):1e20;
        t=d?((i+(d>0))-start)/d:1e20;
    }
    void step(){i+=s;t=(i==end?1e20:t+dt);}
};
struct Unique{
    Grid* g;int* buf;int n=0;
    Unique(Grid* g,int* b):g(g),buf(b){++g->clock;}
    void put(int i){
        if(g->stamp[i]!=g->clock){g->stamp[i]=g->clock;buf[n++]=i;}
    }
};
// id output capacity for BEV is N*N, 3D has one first return per input ray.
extern "C" {
Grid* create(){return new Grid();}
void destroy(Grid* g){delete g;}
void readcells(Grid* g,int dim,int n,int* ids,Cell* out,int* last){
    for(int j=0;j<n;j++){
        int i=ids[j];
        auto c=dim==2?&g->bev[i]:g->lookup(i>>18,(i>>8)&1023,i&255,false);
        out[j]=c?*c:Cell();last[j]=dim==2?g->last[i]:-1;
    }
}
int integrate2(Grid* g,int n,double* o,double* p,uint8_t* valid,int step,int* visited,int* ends){
    Unique seen(g,visited);
    for(int j=0;j<n;j++,p+=3){
        ends[j]=-1;
        double dz=p[2]-o[2],u=1.;
        if(p[2]>.88)u=(.88-o[2])/dz;
        if(p[2]<.12)u=(.12-o[2])/dz;
        if(u<=0)continue;
        Axis x(o[0]*20+1024.5,(o[0]+(p[0]-o[0])*u)*20+1024.5);
        Axis y(o[1]*20+1024.5,(o[1]+(p[1]-o[1])*u)*20+1024.5);
        while(inside2(x.i,y.i)){
            int i=id2(x.i,y.i);
            bool end=x.i==x.end && y.i==y.end;
            bool hit=end && valid[j] && u==1.;
            if(hit)ends[j]=i;
            add(g->bev[i],hit);g->last[i]=step;seen.put(i);
            if(end)break;
            if(x.i==x.end)x.t=1e20; if(y.i==y.end)y.t=1e20;
            if(x.t<y.t)x.step();else y.step();
        }
    }
    return seen.n;
}
void integrate3(Grid* g,int n,double* o,double* p,uint8_t* valid,int* out){
    for(int j=0;j<n;j++,p+=3){
        out[j]=-1;
        Axis x(o[0]*10+512,p[0]*10+512),y(o[1]*10+512,p[1]*10+512),z(o[2]*10+64,p[2]*10+64);
        while(inside3(x.i,y.i,z.i)){
            bool end=x.i==x.end && y.i==y.end && z.i==z.end;
            if(end && valid[j])out[j]=id3(x.i,y.i,z.i);
            add(*g->lookup(x.i,y.i,z.i,true),end && valid[j]);
            if(end)break;
            if(x.i==x.end)x.t=1e20; if(y.i==y.end)y.t=1e20; if(z.i==z.end)z.t=1e20;
            if(x.t<y.t && x.t<z.t)x.step();else if(y.t<z.t)y.step();else z.step();
        }
    }
}
// ray status: -1 unsupported, -2 obstacle inside camera blind zone,
// -3 known clear up to far plane, >=0 first hit.
int predict(Grid* g,Grid* b,int dim,int n,double* o,double* p,int* visited,int* hit,float* ranges){
    Unique seen(g,visited);
    for(int j=0;j<n;j++,p+=3){
        hit[j]=-1;ranges[j]=0;
        double t=0;
        if(dim==2){
            Axis x(o[0]*20+1024.5,p[0]*20+1024.5),y(o[1]*20+1024.5,p[1]*20+1024.5);
            while(t<1 && inside2(x.i,y.i)){
                int i=id2(x.i,y.i);
                int s=state(&g->bev[i]);
                if(!s)break;
                double exit=min(x.t,y.t);
                if(s==2){hit[j]=t<.1?-2:i;ranges[j]=5*t;if(t>=.1)seen.put(i);break;}
                seen.put(i);
                if(exit>=1){hit[j]=-3;ranges[j]=5;break;}
                t=exit;
                if(x.t<y.t)x.step();else y.step();
            }
        }else{
            Axis x(o[0]*10+512,p[0]*10+512),y(o[1]*10+512,p[1]*10+512),z(o[2]*10+64,p[2]*10+64);
            while(t<1 && inside3(x.i,y.i,z.i)){
                int s=state(g->lookup(x.i,y.i,z.i,false));
                if(b)s=max(s,state(b->lookup(x.i,y.i,z.i,false)));
                if(!s)break;
                double exit=min(x.t,min(y.t,z.t));
                if(s==2){
                    hit[j]=t<.1?-2:id3(x.i,y.i,z.i);ranges[j]=5*t;
                    if(t<.1)break;
                }
                // Project the supported ray segment into the common physical height slab.
                for(double u=t;u<min(exit,1.);u+=.007){
                    double height=o[2]+u*(p[2]-o[2]);
                    if(height>=o[2]-.76 && height<=o[2]){
                        int i=floor((o[0]+u*(p[0]-o[0]))*20+1024.5);
                        int k=floor((o[1]+u*(p[1]-o[1]))*20+1024.5);
                        if(inside2(i,k))seen.put(id2(i,k));
                    }
                }
                if(s==2)break;
                if(exit>=1){hit[j]=-3;ranges[j]=5;break;}
                t=exit;
                if(x.t<y.t && x.t<z.t)x.step();else if(y.t<z.t)y.step();else z.step();
            }
        }
    }
    return seen.n;
}
}
