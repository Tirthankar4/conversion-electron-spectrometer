#include "DetectorConstruction.hh"
#include "MagLensTabulatedField3D.hh"
#include "SensitiveDetector.hh"
#include <cmath>
#include <cstdlib>

// Field integration
#include "G4Mag_UsualEqRhs.hh"
#include "G4DormandPrince745.hh"
#include "G4ChordFinder.hh"

#define MAG 1

DetectorConstruction::DetectorConstruction()
{
  fField.Put(0);
}

DetectorConstruction::~DetectorConstruction()
{}

G4VPhysicalVolume* DetectorConstruction::Construct()
{
    //Dataset of Material
    G4NistManager *nist = G4NistManager::Instance();
    
    //Mother Volume
    //Vacuum material
    G4Material *vacuum = nist->FindOrBuildMaterial("G4_Galactic");

    //Defining structure of Material
    G4Box *solidWorld = new G4Box("solidWorld",0.3*m,0.3*m,0.4*m);

    //Integrating structure and material
    G4LogicalVolume *logicWorld = new G4LogicalVolume(solidWorld,vacuum,"logicWorld");

    //Creating the Physical Object
    //G4PVPlacement(rotation,location,logicVolume,name,MotherVolume,boolean-operation,no of extra copies,overlay-error checks if two volume intersect)
    G4VPhysicalVolume *physWorld = new G4PVPlacement(0,G4ThreeVector(0.,0.,0.),logicWorld,"physWorld",0,false,0,true);
    
    //Target
    G4Element *Pb = nist->FindOrBuildElement("Pb");
    G4Material *PbTarget = new G4Material("PbTarget",11.3*g/cm3,1);
    PbTarget->AddElement(Pb,100*perCent);
    G4Tubs *target = new G4Tubs("target",0.*cm,0.35*cm,0.1*cm,0.*deg,360.*deg);
    G4LogicalVolume *logicTarget = new G4LogicalVolume(target,PbTarget, "logicTarget");
    //G4VPhysicalVolume *physTarget = new G4PVPlacement(0,G4ThreeVector(0.,0.,5.75*cm),logicTarget,"physTarget",logicWorld,false,0,true);

    // ---------------------------------------------------------------------
    // Photon shield: one hollow tantalum cone (5 mm bore). Keep the original 30 mm
    // assembly envelope and taper; the former Cu, Sn and Ta/W regions are
    // now all modeled as Geant4's standard pure tantalum material.
    // ---------------------------------------------------------------------
    G4Material *tantalum = nist->FindOrBuildMaterial("G4_Ta");

    const G4double psBore = 0.5*cm;   // 5 mm inner bore (hollow shield)
    // Outer radius tapers linearly across the shield.
    // R(z) = 2.6031cm at z=-1.5cm down to 1.3889cm at z=+1.5cm.

    G4Cons *shieldTa = new G4Cons("shieldTa",psBore,2.6031*cm,psBore,1.3889*cm,1.5*cm,0.*deg,360.*deg);
    G4LogicalVolume *logicShieldTa = new G4LogicalVolume(shieldTa,tantalum,"logicShieldTa");
    new G4PVPlacement(0,G4ThreeVector(0.,0.,0.),logicShieldTa,"physShieldTa",logicWorld,false,0,true);


    // ---------------------------------------------------------------------
    // Detector array (det_conf.pdf layout): eight silicon detectors, each with
    // 300 mm^2 active area and 1500 um depth, arranged in a ring around an
    // empty central region of 5 cm diameter.  Each detector sits in the
    // Type A alumina ring mount (outer radius 13.55 mm, 5.2 mm axial envelope,
    // as in the earlier design); the mounts' inner edges touch the central
    // region, so detector centres lie at 25 + 13.55 = 38.55 mm.
    // ---------------------------------------------------------------------
    G4Element *Si = nist->FindOrBuildElement("Si");
    G4Material *detectorMat = new G4Material("detectorMat",2.32*g/cm3,1);
    detectorMat->AddElement(Si, 100*perCent);
    // Use Geant4's NIST material definition for alumina (Al2O3, 3.97 g/cm3).
    G4Material *detectorMountMat = nist->FindOrBuildMaterial("G4_ALUMINUM_OXIDE");

    const G4double detectorActiveArea = 300.*mm2;
    const G4double detectorActiveRadius = std::sqrt(detectorActiveArea/CLHEP::pi);  // 9.77 mm
    const G4double detectorHalfThickness = 0.75*mm;
    const G4double detectorMountOuterRadius = 13.55*mm;
    const G4double detectorMountHalfThickness = 2.6*mm;
    const G4double centralRegionRadius = 25.*mm;   // empty, 5 cm diameter
    const G4double detectorRingRadius = centralRegionRadius + detectorMountOuterRadius;
    const G4double detectorArrayRotation = 0.*deg;
    const G4double detectorPlaneZ = -72.*mm;

    G4Tubs* solidDetector = new G4Tubs("solidDetector", 0., detectorActiveRadius,
                                       detectorHalfThickness, 0., 360.*deg);
    logicDetector = new G4LogicalVolume(solidDetector, detectorMat, "logicDetector");

    // Type A ring: leaves the active wafer face exposed and blocks the
    // surrounding inactive annulus from contributing detector energy.
    G4Tubs* solidDetectorMount = new G4Tubs("solidDetectorMount",
                                            detectorActiveRadius,
                                            detectorMountOuterRadius,
                                            detectorMountHalfThickness,
                                            0., 360.*deg);
    G4LogicalVolume* logicDetectorMount = new G4LogicalVolume(
        solidDetectorMount, detectorMountMat, "logicDetectorMount");

    // Copy numbers 1--8 identify the detector modules.  One shared logical
    // volume and sensitive detector preserve total-array add-back scoring.
    constexpr G4int numberOfOuterDetectors = 8;
    for (G4int detectorId = 0; detectorId < numberOfOuterDetectors; ++detectorId) {
        const G4double phi = detectorArrayRotation
                           + detectorId * (360.*deg / numberOfOuterDetectors);
        const G4ThreeVector position(detectorRingRadius * std::cos(phi),
                                     detectorRingRadius * std::sin(phi),
                                     detectorPlaneZ);

        new G4PVPlacement(0, position, logicDetector, "physDetector",
                          logicWorld, false, detectorId + 1, true);
        new G4PVPlacement(0, position, logicDetectorMount, "physDetectorMount",
                          logicWorld, false, detectorId + 1, true);
    }

    return physWorld;
}



void DetectorConstruction::ConstructSDandField() {
#if MAG
  if (fField.Get() == 0) {
    const char* fieldFile = std::getenv("ROCKY_FIELD_MAP");
    if (!fieldFile) fieldFile = "../data/jun8_N42.TABLE";  // default: jun8 N42, y-shift -9.01, z-shift -5.755
    G4MagneticField* MagneticLens = new MagLensTabulatedField3D(fieldFile);

    fField.Put(MagneticLens);

    // Equation of motion for a pure magnetic field
    G4Mag_UsualEqRhs* equation = new G4Mag_UsualEqRhs(MagneticLens);

    // High-order embedded RK stepper (Dormand-Prince 7(4)5) for smooth fields
    G4MagIntegratorStepper* stepper = new G4DormandPrince745(equation);

    // Chord finder with tight miss-distance (0.01 mm step-chord sag)
    G4ChordFinder* chordFinder = new G4ChordFinder(MagneticLens, 0.01*mm, stepper);

    G4FieldManager* FieldMgr = 
	  G4TransportationManager::GetTransportationManager()->GetFieldManager();

    FieldMgr->SetDetectorField(fField.Get());
    FieldMgr->SetChordFinder(chordFinder);

    // Tight integration accuracy for correct helical tracking
    FieldMgr->GetChordFinder()->SetDeltaChord(0.01*mm);   // chord-arc sag tolerance
    FieldMgr->SetDeltaIntersection(0.001*mm);              // boundary-crossing precision
    FieldMgr->SetDeltaOneStep(0.001*mm);                   // per-step position accuracy
    FieldMgr->SetMinimumEpsilonStep(1e-6);                 // relative accuracy (lower)
    FieldMgr->SetMaximumEpsilonStep(1e-5);                 // relative accuracy (upper)
  }
#endif
  SensitiveDetector *sensDet = new SensitiveDetector("SensitiveDetector");

  logicDetector->SetSensitiveDetector(sensDet);
  
  }
