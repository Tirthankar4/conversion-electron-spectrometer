#include "MagLensTabulatedField3D.hh"
#include "G4SystemOfUnits.hh"
#include <iostream>

using namespace std;

MagLensTabulatedField3D::MagLensTabulatedField3D(const char* filename)
{
    // Coordinate offsets are now applied during conversion (comsol_to_table.py)
    // so no hardcoded offset is needed here.
    double zoffset = 0.0;
    //
    double lenUnit= meter;
    double fieldUnit= tesla;

    ifstream file(filename);
    
    file >> nx >> ny >> nz;
    xField.resize( nx );
    yField.resize( nx );
    zField.resize( nx );
    int ix, iy, iz;
    for (ix=0; ix<nx; ix++) {
        xField[ix].resize(ny);
        yField[ix].resize(ny);
        zField[ix].resize(ny);
        for (iy=0; iy<ny; iy++) {
            xField[ix][iy].resize(nz);
            yField[ix][iy].resize(nz);
            zField[ix][iy].resize(nz);
        }
  }
  /*
  do {
    file.getline(buffer,256);
  } while ( buffer[1] != 0);
  */
  // Read in the data
  double xval,yval,zval,bx,by,bz;
  double permeability; // Not used in this example.
  for (ix=0; ix<nx; ix++) {
    for (iy=0; iy<ny; iy++) {
      for (iz=0; iz<nz; iz++) {
        file >> xval >> yval >> zval >> bx >> by >> bz ;
        if ( ix==0 && iy==0 && iz==0 ) {
          minx = xval * lenUnit;
          miny = yval * lenUnit;
          //Offset
          minz = (zval-zoffset) * lenUnit;
        }
        xField[ix][iy][iz] = bx * fieldUnit;
        yField[ix][iy][iz] = by * fieldUnit;
        zField[ix][iy][iz] = bz * fieldUnit;
      }
    }
  }
  file.close();
  //cout << xval << bz << zval;
  maxx = xval * lenUnit;
  maxy = yval * lenUnit;
  //Offset
  maxz = (zval-zoffset) * lenUnit;

  dx = maxx - minx;
  dy = maxy - miny;
  dz = maxz - minz;

  // ── Startup diagnostic ──────────────────────────────────────────────────
  std::cout << "\n[MagLensTabulatedField3D] Loaded: " << filename << "\n"
            << "  Grid    : " << nx << " x " << ny << " x " << nz << "\n"
            << "  X cover : " << minx/cm << " to " << maxx/cm << " cm\n"
            << "  Y cover : " << miny/cm << " to " << maxy/cm << " cm\n"
            << "  Z cover : " << minz/cm << " to " << maxz/cm << " cm\n"
            << "  Key Geant4 positions (for reference):\n"
            << "    Source  : z = +4.30 cm  " << (minz/cm <= 4.30 && 4.30 <= maxz/cm ? "[INSIDE]" : "[OUTSIDE!]") << "\n"
            << "    Shield  : z =  0.00 cm  " << (minz/cm <= 0.00 && 0.00 <= maxz/cm ? "[INSIDE]" : "[OUTSIDE!]") << "\n"
            << "    Detector: z = -7.20 cm  " << (minz/cm <= -7.20 && -7.20 <= maxz/cm ? "[INSIDE]" : "[OUTSIDE!]") << "\n"
            << std::endl;
}

void MagLensTabulatedField3D::GetFieldValue( const  double Point[4],
		                double *Bfield ) const 
{
  double x = Point[0];
  double y = Point[1];
  double z = Point[2] ;

  if ( x>=minx && x<=maxx &&
       y>=miny && y<=maxy && 
       z>=minz && z<=maxz ) {
    
    // Position of given point within region, normalized to the range
    // [0,1]
    double xfraction = (x - minx) / dx;
    double yfraction = (y - miny) / dy; 
    double zfraction = (z - minz) / dz;

    // Need addresses of these to pass to modf below.
    // modf uses its second argument as an OUTPUT argument.
    double xdindex, ydindex, zdindex;
    
    // Position of the point within the cuboid defined by the
    // nearest surrounding tabulated points
    double xlocal = ( std::modf(xfraction*(nx-1), &xdindex));
    double ylocal = ( std::modf(yfraction*(ny-1), &ydindex));
    double zlocal = ( std::modf(zfraction*(nz-1), &zdindex));
    
    // The indices of the nearest tabulated point whose coordinates
    // are all less than those of the given point
    int xindex = static_cast<int>(xdindex);
    int yindex = static_cast<int>(ydindex);
    int zindex = static_cast<int>(zdindex);

    // Clamp indices so that [index+1] never exceeds array bounds.
    // At the exact upper boundary, fraction=1.0 → index=N-1, and
    // the interpolation would read array[N] (garbage memory).
    if (xindex >= nx-1) { xindex = nx-2; xlocal = 1.0; }
    if (yindex >= ny-1) { yindex = ny-2; ylocal = 1.0; }
    if (zindex >= nz-1) { zindex = nz-2; zlocal = 1.0; }

        // Full 3-dimensional version
    Bfield[0] =
      xField[xindex  ][yindex  ][zindex  ] * (1-xlocal) * (1-ylocal) * (1-zlocal) +
      xField[xindex  ][yindex  ][zindex+1] * (1-xlocal) * (1-ylocal) *    zlocal  +
      xField[xindex  ][yindex+1][zindex  ] * (1-xlocal) *    ylocal  * (1-zlocal) +
      xField[xindex  ][yindex+1][zindex+1] * (1-xlocal) *    ylocal  *    zlocal  +
      xField[xindex+1][yindex  ][zindex  ] *    xlocal  * (1-ylocal) * (1-zlocal) +
      xField[xindex+1][yindex  ][zindex+1] *    xlocal  * (1-ylocal) *    zlocal  +
      xField[xindex+1][yindex+1][zindex  ] *    xlocal  *    ylocal  * (1-zlocal) +
      xField[xindex+1][yindex+1][zindex+1] *    xlocal  *    ylocal  *    zlocal ;
    Bfield[1] =
      yField[xindex  ][yindex  ][zindex  ] * (1-xlocal) * (1-ylocal) * (1-zlocal) +
      yField[xindex  ][yindex  ][zindex+1] * (1-xlocal) * (1-ylocal) *    zlocal  +
      yField[xindex  ][yindex+1][zindex  ] * (1-xlocal) *    ylocal  * (1-zlocal) +
      yField[xindex  ][yindex+1][zindex+1] * (1-xlocal) *    ylocal  *    zlocal  +
      yField[xindex+1][yindex  ][zindex  ] *    xlocal  * (1-ylocal) * (1-zlocal) +
      yField[xindex+1][yindex  ][zindex+1] *    xlocal  * (1-ylocal) *    zlocal  +
      yField[xindex+1][yindex+1][zindex  ] *    xlocal  *    ylocal  * (1-zlocal) +
      yField[xindex+1][yindex+1][zindex+1] *    xlocal  *    ylocal  *    zlocal ;
    Bfield[2] =
      zField[xindex  ][yindex  ][zindex  ] * (1-xlocal) * (1-ylocal) * (1-zlocal) +
      zField[xindex  ][yindex  ][zindex+1] * (1-xlocal) * (1-ylocal) *    zlocal  +
      zField[xindex  ][yindex+1][zindex  ] * (1-xlocal) *    ylocal  * (1-zlocal) +
      zField[xindex  ][yindex+1][zindex+1] * (1-xlocal) *    ylocal  *    zlocal  +
      zField[xindex+1][yindex  ][zindex  ] *    xlocal  * (1-ylocal) * (1-zlocal) +
      zField[xindex+1][yindex  ][zindex+1] *    xlocal  * (1-ylocal) *    zlocal  +
      zField[xindex+1][yindex+1][zindex  ] *    xlocal  *    ylocal  * (1-zlocal) +
      zField[xindex+1][yindex+1][zindex+1] *    xlocal  *    ylocal  *    zlocal ;

  } 
  else {
    Bfield[0] = 0.;
    Bfield[1] = 0.;
    Bfield[2] = 0.;
  }
}                       