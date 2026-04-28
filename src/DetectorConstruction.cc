#include "DetectorConstruction.hh"

#include <G4Box.hh>
#include <G4LogicalVolume.hh>
#include <G4Material.hh>
#include <G4NistManager.hh>
#include <G4PVPlacement.hh>
#include <G4RotationMatrix.hh>
#include <G4SubtractionSolid.hh>
#include <G4SystemOfUnits.hh>
#include <G4Tubs.hh>
#include <G4ThreeVector.hh>
#include <G4VisAttributes.hh>

G4VPhysicalVolume* DetectorConstruction::Construct() {
  auto* nist = G4NistManager::Instance();
  auto* world_mat = nist->FindOrBuildMaterial("G4_Galactic");
  auto* ge_mat = nist->FindOrBuildMaterial("G4_Ge");

  // World
  const auto world_half = 0.5 * m;
  auto* world_solid = new G4Box("World", world_half, world_half, world_half);
  auto* world_lv = new G4LogicalVolume(world_solid, world_mat, "World");
  auto* world_pv = new G4PVPlacement(nullptr, {}, world_lv, "World", nullptr, false, 0);

  // HPGe crystal (Canberra GC5019 coaxial, nominal)
  // radius=30.5 mm, length=57 mm, bore radius=5 mm, bore length=46 mm.
  const auto xtal_radius = 30.5 * mm;
  const auto xtal_halfz = 0.5 * 57.0 * mm;
  const auto bore_radius = 5.0 * mm;
  const auto bore_halfz = 0.5 * 46.0 * mm;

  auto* xtal_outer = new G4Tubs("XtalOuter", 0.0, xtal_radius, xtal_halfz, 0.0, 360.0 * deg);
  auto* bore = new G4Tubs("XtalBore", 0.0, bore_radius, bore_halfz, 0.0, 360.0 * deg);

  // The "hole" extends from the top surface downward.
  // With crystal centered at z=0, top surface is at +xtal_halfz.
  // Bore center is therefore at z = +xtal_halfz - bore_halfz.
  const auto bore_center_z = xtal_halfz - bore_halfz;
  auto* xtal_solid = new G4SubtractionSolid(
      "HPGeCrystal",
      xtal_outer,
      bore,
      nullptr,
      G4ThreeVector(0, 0, bore_center_z));

  auto* xtal_lv = new G4LogicalVolume(xtal_solid, ge_mat, "HPGeCrystal");
  new G4PVPlacement(nullptr, {}, xtal_lv, "HPGeCrystal", world_lv, false, 0);

  // Visualization
  world_lv->SetVisAttributes(G4VisAttributes::GetInvisible());
  auto* ge_vis = new G4VisAttributes(G4Colour(0.2, 0.6, 1.0, 0.25));
  ge_vis->SetForceSolid(true);
  xtal_lv->SetVisAttributes(ge_vis);

  fScoringVolume = xtal_lv;
  return world_pv;
}

