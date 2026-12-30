1; % script with local functions
% Run from the directory containing this file. Requires GNU Octave.
% Direct angular integration after eliminating the observation radius.
% No scipy, Bessel library, or Python-generated quadrature nodes.
function b = trig_mom(p,k,x)
  c = sqrt(p)*cos(x);
  f = exp(-p)/(2*pi) + c.*exp(-p*sin(x).^2).*erfc(-c)/(2*sqrt(pi));
  assert(abs(2*pi*mean(f)-1)<1e-11);
  b = 2*pi*mean(f.*cos(k*x));
endfunction
out=zeros(200,8); idx=0;
for n=[4096,8192]
  x=((0:n-1)+0.5)*2*pi/n;
  for w=[.1,1,10,100,1050]
    for a=[.2,1/3,.5,2/3,.8]
      for s=[1,2,3,5]
        tic;
        t=trig_mom(w*a,s,x);
        v=trig_mom(w*(1-a),1+s,x);
        idx+=1;
        out(idx,:)=[n,w,a,s,t,v,2*(1-t*v),toc];
      endfor
    endfor
  endfor
endfor
assert(idx==200);
fid=fopen('octave.csv','w');
fprintf(fid,'nodes,P,f,r,first,second,risk,seconds\n');
fprintf(fid,'%d,%.17g,%.17g,%d,%.17g,%.17g,%.17g,%.10g\n',out');
fclose(fid);
fprintf('Angular route: %d rows, largest change %.5g\n',idx,max(abs(out(1:100,7)-out(101:end,7))));
