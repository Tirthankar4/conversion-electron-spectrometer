#include <iostream>
#include <cmath>
#include "PrimaryGeneratorAction.hh"
#include "Randomize.hh"    // G4UniformRand()
using namespace std;

PrimaryGeneratorAction::PrimaryGeneratorAction()
{
    fParticleGun = new G4ParticleGun(1);

    // One-time defaults: particle type, source position, and momentum.
    // These can be overridden at runtime via macro commands:
    //   /gun/energy  350 keV      (sets kinetic energy directly)
    //   /gun/momentum 700 keV     (sets momentum p in keV/c)
    //   /gun/position 0 0 4.3 cm
    G4ParticleTable     *particleTable = G4ParticleTable::GetParticleTable();
    G4ParticleDefinition *particle     = particleTable->FindParticle("e-");

    fParticleGun->SetParticleDefinition(particle);
    fParticleGun->SetParticlePosition(G4ThreeVector(0., 0., 4.3 * cm));
    fParticleGun->SetParticleMomentum(400.0 * keV);  // default ~138 keV KE
}

PrimaryGeneratorAction::~PrimaryGeneratorAction()
{
    delete fParticleGun;
}

void PrimaryGeneratorAction::GeneratePrimaries(G4Event *anEvent)
{
    // Isotropic emission over full 4π sphere.
    // Sample cos(θ) uniformly on [-1, 1] for correct solid-angle weighting.
    G4double phi      = G4UniformRand() * 2.0 * M_PI;
    G4double cosTheta = 2.0 * G4UniformRand() - 1.0;
    G4double sinTheta = std::sqrt(1.0 - cosTheta * cosTheta);
    G4ThreeVector mom(sinTheta * std::cos(phi),
                      sinTheta * std::sin(phi),
                      cosTheta);

    fParticleGun->SetParticleMomentumDirection(mom);
    fParticleGun->GeneratePrimaryVertex(anEvent);
}