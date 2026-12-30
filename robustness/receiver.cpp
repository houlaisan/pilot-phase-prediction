// Enumerate all twelve physical slopes. Output mean chord losses to stdout.
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
int main(){
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
#endif
    const std::uint16_t one=1;
    if(!std::numeric_limits<double>::is_iec559 || sizeof(double)!=8 ||
       *reinterpret_cast<const unsigned char*>(&one)!=1) return 2;
    constexpr std::array<double,7> gains={-.5,0.,.25,.5,.75,1.,1.5};
    const double pi=std::acos(-1.0);
    std::ios::sync_with_stdio(false);
    std::cout<<std::setprecision(17);
    for(int cell=0;cell<8;++cell){
        double hdr[4];
        if(!std::cin.read(reinterpret_cast<char*>(hdr),sizeof hdr)) return 3;
        if(!(hdr[0]==2 || hdr[0]==10)||!(hdr[1]==10 || hdr[1]==11)||
           !(hdr[2]>0 && hdr[2]<480) || hdr[3]!=65536) return 4;
        const int h=int(hdr[0]), m=int(hdr[1]), n=int(hdr[3]);
        const double root=std::sqrt(hdr[2]);
        std::array<long double,7> loss{};
        std::array<double,12> cs{},sn{};
        for(int j=0;j<12;j++){
            const double angle=(m*j%12)*pi/6;
            cs[j]=std::cos(angle);sn[j]=std::sin(angle);
        }
        for(int i=0;i<n;i++){
            // Complex pilot outputs at 0, m, 12, then the unwrapped target phase.
            double v[7];if(!std::cin.read(reinterpret_cast<char*>(v),sizeof v))return 5;
            for(double a:v) if(!std::isfinite(a))return 6;
            double x=std::atan2(v[1],v[0]),y=std::atan2(v[5],v[4]);
            double mid=x+m*(y-x)/12, co=std::cos(mid),si=std::sin(mid);
            double ar=v[2]*co+v[3]*si,ai=v[3]*co-v[2]*si;
            double best=std::numeric_limits<double>::infinity();
            int k=0;
            for(int j=0;j<12;++j){
                double dx=ar-root*cs[j],dy=ai-root*sn[j],r=dx*dx+dy*dy;
                if(r<best){k=j;best=r;}
            }
            double phase=y+h*((y-x)+2*pi*k)/12-v[6];
            double delta=(12+2*h)*(2*m-12)*root*(ai*cs[k]-ar*sn[k])/(144.*480);
            for(int j=0;j<7;++j)loss[j]+=2-2*std::cos(phase+gains[j]*delta);
        }
        for(int j=0;j<7;++j)std::cout<<double(loss[j]/n)<<(j==6?'\n':' ');
    }
    return std::cin.peek()==std::char_traits<char>::eof()?0:7;
}
